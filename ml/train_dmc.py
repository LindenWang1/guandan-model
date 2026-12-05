"""Deep Monte Carlo self-play training for the Guandan agent (DouZero style).

Loop, repeated every iteration:
  1. Actor processes (node agents/selfplay.mjs) play hands with the current network
     in all four seats, with epsilon-random exploration, and write one sample per
     decision: (state, chosen action, the hand's final result for that team).
  2. While they play, the learner fits Q(state, action) to those results by mean
     squared error on a replay buffer of recent samples.
  3. The new weights are exported for the next round of actors.

    python ml/train_dmc.py --run runs/selfplay --hours 5

Everything is seeded. Training deals start at 10,000,000 + seed × 100,000,000,
far from the evaluation deals (below 1,000,000), so the agent is never tested
on a deal it trained on, and runs with different --seed values never share a
deal (for up to 1,000 iterations). Seed 0 reproduces the earlier runs exactly.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from dmc import QNet, export_json, import_json, load_samples  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def epsilon_at(it: int, args) -> float:
    frac = min(1.0, it / max(1, args.eps_decay_iters))
    return args.eps_start + (args.eps_end - args.eps_start) * frac


def start_actors(weights: Path, it: int, args, out_dir: Path):
    procs = []
    eps = epsilon_at(it, args)
    for w in range(args.actors):
        seed = 10_000_000 + args.seed * 100_000_000 + it * 100_000 + w * 10_000
        out = out_dir / f"batch_{it:05d}_{w}.bin"
        cmd = [
            "node", str(ROOT / "agents" / "selfplay.mjs"),
            "--weights", str(weights), "--hands", str(args.hands),
            "--seed", str(seed), "--epsilon", f"{eps:.4f}", "--out", str(out),
            "--mix", str(args.mix), "--opponents", args.opponents,
        ]
        if args.takeover_plays is not None:
            cmd += ["--takeover-plays", str(args.takeover_plays)]
        if args.takeover is not None:
            cmd += ["--takeover", "Infinity" if args.takeover == float("inf") else str(args.takeover)]
        procs.append((subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True), out))
    return procs, eps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--max-iters", type=int, default=100_000)
    ap.add_argument("--actors", type=int, default=3)
    ap.add_argument("--hands", type=int, default=300, help="hands per actor per iteration")
    ap.add_argument("--buffer", type=int, default=400_000)
    ap.add_argument("--steps", type=int, default=200, help="learner steps per iteration")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eps-start", type=float, default=0.10)
    ap.add_argument("--eps-end", type=float, default=0.02)
    ap.add_argument("--eps-decay-iters", type=int, default=150)
    ap.add_argument("--mix", type=float, default=0.0, help="share of hands vs a built-in AI")
    ap.add_argument("--opponents", default="hard,expert")
    ap.add_argument("--checkpoint-every", type=int, default=10)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", type=Path, help="start from these weights (JSON) instead of random")
    ap.add_argument("--takeover", type=float, default=None,
                    help="actors let the partner keep a winning trick unless taking over is "
                         "expected to gain more than this many levels (inf: always)")
    ap.add_argument("--takeover-plays", type=int, default=None,
                    help="actors take a winning trick from the partner only with a play that "
                         "leaves this many plays or fewer to finish")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    run = args.run
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run / "tmp").mkdir(exist_ok=True)
    latest = run / "latest.json"
    log_path = run / "train_log.csv"

    if args.resume and latest.exists():
        model = import_json(latest)
        state = json.loads((run / "state.json").read_text())
        it0, hands_done, samples_done, elapsed0 = (
            state["iteration"], state["hands"], state["samples"], state["seconds"])
    else:
        model = import_json(args.init) if args.init else QNet()
        it0, hands_done, samples_done, elapsed0 = 0, 0, 0, 0.0
        (run / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(
                ["iteration", "hands", "samples", "seconds", "epsilon", "loss",
                 "mean_return", "buffer"])
        export_json(model, latest, {"iteration": 0, "hands": 0})
        shutil.copy(latest, run / "checkpoints" / "iter_00000.json")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    buf_s = np.zeros((0, 376), np.uint8)
    buf_a = np.zeros((0, 141), np.uint8)
    buf_r = np.zeros((0,), np.float32)
    t_start = time.time() - elapsed0
    it = it0
    rng = np.random.default_rng(args.seed)

    while it < args.max_iters and (time.time() - t_start) < args.hours * 3600:
        procs, eps = start_actors(latest, it, args, run / "tmp")
        # Learn from the existing buffer while the actors play.
        losses = []
        if len(buf_r) >= args.batch * 4:
            model.train()
            for _ in range(args.steps):
                idx = rng.integers(0, len(buf_r), args.batch)
                s = torch.from_numpy(buf_s[idx].astype(np.float32) / 255.0)
                a = torch.from_numpy(buf_a[idx].astype(np.float32) / 255.0)
                r = torch.from_numpy(buf_r[idx])
                loss = torch.mean((model(s, a) - r) ** 2)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()
                losses.append(loss.item())
        new_r = []
        for p, out in procs:
            stdout, _ = p.communicate()
            if p.returncode != 0:
                raise SystemExit(f"actor failed: {stdout}")
            stats = json.loads(stdout.strip().splitlines()[-1])
            hands_done += stats["hands"]
            data = load_samples(out)
            out.unlink()
            samples_done += len(data)
            buf_s = np.concatenate([buf_s, data["s"]])[-args.buffer:]
            buf_a = np.concatenate([buf_a, data["a"]])[-args.buffer:]
            buf_r = np.concatenate([buf_r, data["r"]])[-args.buffer:]
            new_r.append(data["r"])
        it += 1
        elapsed = time.time() - t_start
        export_json(model, latest, {"iteration": it, "hands": hands_done})
        if it % args.checkpoint_every == 0:
            shutil.copy(latest, run / "checkpoints" / f"iter_{it:05d}.json")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                it, hands_done, samples_done, round(elapsed, 1), round(eps, 4),
                round(float(np.mean(losses)), 5) if losses else "",
                round(float(np.mean(np.concatenate(new_r))), 4), len(buf_r)])
        (run / "state.json").write_text(json.dumps(
            {"iteration": it, "hands": hands_done, "samples": samples_done, "seconds": elapsed}))
        if it % 10 == 0:
            print(f"iter {it} hands {hands_done} samples {samples_done} "
                  f"loss {np.mean(losses) if losses else float('nan'):.4f} "
                  f"{elapsed/60:.1f} min", flush=True)
    shutil.copy(latest, run / "checkpoints" / f"iter_{it:05d}.json")
    print("done", it, hands_done, flush=True)


if __name__ == "__main__":
    main()
