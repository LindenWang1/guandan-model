"""Deep Monte Carlo self-play on whole matches (features version 2).

The same loop as ml/train_dmc.py, with three changes:
  1. Actors (node agents/matchplay.mjs) play whole matches under a ruleset of
     rules/competition.mjs, from level 2 until a team passes A, so every
     level, the tribute and the Ace stage occur as in competition.
  2. The network also chooses the card to return and, on ties, the card to
     pay as tribute, scored like any other action.
  3. The target adds the match result to the hand result (dmc2.target):
         hand + match_weight * discount ** (hands still to come) * match
     so a choice is valued by what it does for the match, not only the hand.

    python ml/train_match.py --run runs/match --hours 5

    # start from the published single-hand agent's card play
    python ml/train_match.py --run runs/match --init-v1 models/selfplay-phase6.json

--resume continues a run from latest.json with its optimizer state; the
replay buffer is not saved, so it refills from new matches first.

Everything is seeded. Actor seeds are 1,000,000,000 + seed * 10,000,000 +
iteration * 1,000 + actor * 100 + match, far from every evaluation seed, and
runs with different --seed values never share a match (for up to 10,000
iterations, 10 actors and 100 matches per actor).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from dmc2 import (  # noqa: E402
    QNet2, export_json, feature_dims, from_version1, import_json, load_samples, sample_dtype,
    target)

ROOT = Path(__file__).resolve().parent.parent


def epsilon_at(it: int, args) -> float:
    frac = min(1.0, it / max(1, args.eps_decay_iters))
    return args.eps_start + (args.eps_end - args.eps_start) * frac


def actor_seed(args, it: int, w: int) -> int:
    return 1_000_000_000 + args.seed * 10_000_000 + it * 1_000 + w * 100


def start_actors(weights: Path, it: int, args, out_dir: Path):
    procs = []
    eps = epsilon_at(it, args)
    for w in range(args.actors):
        out = out_dir / f"batch_{it:05d}_{w}.bin"
        cmd = [
            "node", str(ROOT / "agents" / "matchplay.mjs"),
            "--weights", str(weights), "--matches", str(args.matches),
            "--seed", str(actor_seed(args, it, w)), "--epsilon", f"{eps:.4f}",
            "--out", str(out), "--ruleset", args.ruleset,
            "--max-hands", str(args.max_hands),
            "--mix", str(args.mix), "--opponents", args.opponents,
        ]
        procs.append((subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True), out))
    return procs, eps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--max-iters", type=int, default=10_000)
    ap.add_argument("--actors", type=int, default=3)
    ap.add_argument("--matches", type=int, default=4, help="matches per actor per iteration")
    ap.add_argument("--ruleset", default="official", choices=["official", "openguandan", "webgame"])
    ap.add_argument("--max-hands", type=int, default=80)
    ap.add_argument("--buffer", type=int, default=600_000)
    ap.add_argument("--steps", type=int, default=200, help="learner steps per iteration")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", default="512,256,128")
    ap.add_argument("--match-weight", type=float, default=1.0)
    ap.add_argument("--discount", type=float, default=0.9)
    ap.add_argument("--eps-start", type=float, default=0.10)
    ap.add_argument("--eps-end", type=float, default=0.02)
    ap.add_argument("--eps-decay-iters", type=int, default=150)
    ap.add_argument("--mix", type=float, default=0.0, help="share of matches vs a built-in AI")
    ap.add_argument("--opponents", default="hard,expert")
    ap.add_argument("--checkpoint-every", type=int, default=10)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", type=Path, help="start from these weights (version 2 JSON)")
    ap.add_argument("--partner-pass", action="store_true",
                    help="pass whenever the partner is winning the trick (the rule of the "
                         "published agent, neural-pass, and every built-in level); saved "
                         "in the network, so it plays with the rule wherever it is loaded")
    ap.add_argument("--init-v1", type=Path,
                    help="start from a version 1 network (dmc2.from_version1); --hidden is ignored")
    args = ap.parse_args()
    if args.init and args.init_v1:
        raise SystemExit("give --init or --init-v1, not both")
    if not 0 <= args.seed < 100:
        raise SystemExit("--seed must be 0 to 99 (seed ranges must not overlap)")
    if args.actors > 10 or args.matches > 100 or args.max_iters > 10_000:
        raise SystemExit("at most 10 actors, 100 matches each, 10,000 iterations")

    state_dim, action_dim = feature_dims()
    dtype = sample_dtype(state_dim, action_dim)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    run = args.run
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run / "tmp").mkdir(exist_ok=True)
    latest = run / "latest.json"
    log_path = run / "train_log.csv"
    hidden = tuple(int(x) for x in args.hidden.split(","))

    extra = {"partner_pass": True} if args.partner_pass else None
    if args.resume and latest.exists():
        if json.loads(latest.read_text()).get("partner_pass", False) != args.partner_pass:
            raise SystemExit("--partner-pass must match the run being resumed")
        model = import_json(latest)
        state = json.loads((run / "state.json").read_text())
        it0, matches_done, hands_done, samples_done, elapsed0 = (
            state["iteration"], state["matches"], state["hands"], state["samples"],
            state["seconds"])
    else:
        if args.init:
            model = import_json(args.init)
        elif args.init_v1:
            model = from_version1(args.init_v1, state_dim, action_dim)
        else:
            model = QNet2(state_dim, action_dim, hidden)
        if (model.state_dim, model.action_dim) != (state_dim, action_dim):
            raise SystemExit("--init network does not match the current features")
        it0, matches_done, hands_done, samples_done, elapsed0 = 0, 0, 0, 0, 0.0
        (run / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(
                ["iteration", "matches", "hands", "samples", "seconds", "epsilon", "loss",
                 "mean_target", "team0_match_wins", "finished", "buffer"])
        export_json(model, latest, {"iteration": 0, "matches": 0}, extra)
        shutil.copy(latest, run / "checkpoints" / "iter_00000.json")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    opt_path = run / "optimizer.pt"
    if args.resume and latest.exists() and opt_path.exists():
        opt.load_state_dict(torch.load(opt_path))
    buf_s = np.zeros((0, state_dim), np.uint8)
    buf_a = np.zeros((0, action_dim), np.uint8)
    buf_y = np.zeros((0,), np.float32)
    t_start = time.time() - elapsed0
    it = it0
    rng = np.random.default_rng(args.seed)

    while it < args.max_iters and (time.time() - t_start) < args.hours * 3600:
        procs, eps = start_actors(latest, it, args, run / "tmp")
        losses = []
        if len(buf_y) >= args.batch * 4:
            model.train()
            for _ in range(args.steps):
                idx = rng.integers(0, len(buf_y), args.batch)
                s = torch.from_numpy(buf_s[idx].astype(np.float32) / 255.0)
                a = torch.from_numpy(buf_a[idx].astype(np.float32) / 255.0)
                y = torch.from_numpy(buf_y[idx])
                loss = torch.mean((model(s, a) - y) ** 2)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                opt.step()
                losses.append(loss.item())
        new_y, wins, finished = [], 0, 0
        for p, out in procs:
            stdout, _ = p.communicate()
            if p.returncode != 0:
                raise SystemExit(f"actor failed: {stdout}")
            stats = json.loads(stdout.strip().splitlines()[-1])
            matches_done += stats["matches"]
            hands_done += stats["hands"]
            wins += stats["team0Wins"]
            finished += stats["finished"]
            data = load_samples(out, dtype)
            out.unlink()
            samples_done += len(data)
            y = target(data["hand"], data["match"], data["after"].astype(np.float32),
                       args.match_weight, args.discount).astype(np.float32)
            buf_s = np.concatenate([buf_s, data["s"]])[-args.buffer:]
            buf_a = np.concatenate([buf_a, data["a"]])[-args.buffer:]
            buf_y = np.concatenate([buf_y, y])[-args.buffer:]
            new_y.append(y)
        it += 1
        elapsed = time.time() - t_start
        export_json(model, latest, {"iteration": it, "matches": matches_done, "hands": hands_done},
                    extra)
        if it % args.checkpoint_every == 0:
            shutil.copy(latest, run / "checkpoints" / f"iter_{it:05d}.json")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                it, matches_done, hands_done, samples_done, round(elapsed, 1), round(eps, 4),
                round(float(np.mean(losses)), 5) if losses else "",
                round(float(np.mean(np.concatenate(new_y))), 4), wins, finished, len(buf_y)])
        torch.save(opt.state_dict(), opt_path.with_suffix(".tmp"))
        opt_path.with_suffix(".tmp").replace(opt_path)
        (run / "state.json").write_text(json.dumps({
            "iteration": it, "matches": matches_done, "hands": hands_done,
            "samples": samples_done, "seconds": elapsed}))
        if it % 10 == 0:
            print(f"iter {it} matches {matches_done} hands {hands_done} samples {samples_done} "
                  f"loss {np.mean(losses) if losses else float('nan'):.4f} "
                  f"{elapsed / 60:.1f} min", flush=True)
    shutil.copy(latest, run / "checkpoints" / f"iter_{it:05d}.json")
    print("done", it, matches_done, hands_done, flush=True)


if __name__ == "__main__":
    main()
