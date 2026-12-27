"""PPO fine-tuning on whole matches, after Deep Monte Carlo (features version 2).

Deep Monte Carlo (ml/train_match.py) learns what each choice is worth when
the rest of the match is played by the current agent with a little random
exploration. PPO then improves the policy directly. As in DanZero+ (Zhao et
al., 2023, arXiv 2312.02561), the DMC network stays fixed and proposes its
top_k options at every choice (k = 2 was their best setting), and the policy
chooses among them. The policy starts as a copy of the DMC network read as a
softmax: it chooses an option with probability proportional to
exp(score / temperature). It is exported to the same JSON, carrying the DMC
network as "proposal", so the same Node code plays it. --top-k 0 lets the
policy choose among all options. A separate value network V(state) serves as
the baseline.

Loop, repeated every iteration:
  1. Actors (node agents/matchplay.mjs --temperature t) play whole matches
     with the current policy in all four seats and write every choice with
     all of its options and the log-probability of the option taken.
  2. Each team's choices in a match form one trajectory. Its rewards are the
     hand results (levels / 3) at the team's last choice of each hand, plus
     match_weight times the match result at its last choice of the match.
     Advantages come from generalised advantage estimation (GAE) with V.
  3. The policy and value networks take several passes of minibatch steps on
     the clipped PPO objective, with an entropy bonus.

    python ml/train_ppo.py --run runs/ppo --init runs/match/latest.json --hours 5

Actor seeds are 1,500,000,000 + seed * 5,000,000 + iteration * 1,000 +
actor * 100 + match. With the seeds used so far (all below 50) they stay
apart from every other seed range in this project; ml/train_match.py from
seed 50 and ml/train_dmc.py from seed 14 would reach into them. A run of up
to 5,000 iterations stays within its own seed's range. A longer run takes the
ranges of the seeds after its own as well (a run of 28,070 iterations with
--seed 70 takes those of seeds 70 to 75), so it must use a seed from 50 to
99, and no other run may use the seeds it takes.

Every --state-every iterations, and after its last iteration (but not when
--hours stops it), the run saves everything it needs to go on (both
networks, both optimizers and the random state) to state.pt. --resume goes
on from there, and the run then plays and learns exactly as if it had never
stopped.

    python ml/train_ppo.py --run runs/ppo --init runs/match/latest.json --resume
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
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from dmc2 import export_json, feature_dims, import_json  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
HEADER = np.dtype([
    ("n", "<u2"), ("pick", "<u2"), ("logp", "<f4"), ("kind", "u1"), ("team", "u1"),
    ("ends", "u1"), ("hand", "<f4"), ("match", "<f4"), ("index", "<u4"),
])
assert HEADER.itemsize == 23  # PPO_HEADER_BYTES in agents/matchplay.mjs


def read_ppo(path: Path, state_dim: int, action_dim: int):
    """Parses a --temperature file of agents/matchplay.mjs."""
    raw = np.fromfile(path, dtype=np.uint8)
    heads, states, options, offsets = [], [], [], [0]
    o = 0
    while o < raw.size:
        h = raw[o:o + HEADER.itemsize].view(HEADER)[0]
        o += HEADER.itemsize
        n = int(h["n"])
        if not 2 <= n or h["pick"] >= n:
            raise ValueError(f"{path}: bad record at byte {o}")
        heads.append(h)
        states.append(raw[o:o + state_dim])
        o += state_dim
        options.append(raw[o:o + n * action_dim].reshape(n, action_dim))
        o += n * action_dim
        offsets.append(offsets[-1] + n)
    if o != raw.size:
        raise ValueError(f"{path}: trailing bytes")
    heads = np.array(heads, dtype=HEADER)
    return heads, np.stack(states), np.concatenate(options), np.array(offsets)


def gae(heads, values, args):
    """Advantages and returns for every choice; trajectories are (match, team)."""
    n = len(heads)
    adv = np.zeros(n, np.float32)
    ret = np.zeros(n, np.float32)
    key = heads["index"].astype(np.int64) * 2 + heads["team"]
    for k in np.unique(key):
        idx = np.nonzero(key == k)[0]  # chronological within a match
        r = np.where(heads["ends"][idx] & 1, heads["hand"][idx], 0.0) \
            + np.where(heads["ends"][idx] & 2, args.match_weight * heads["match"][idx], 0.0)
        v = values[idx]
        last = 0.0
        for t in range(len(idx) - 1, -1, -1):
            v_next = v[t + 1] if t + 1 < len(idx) else 0.0
            delta = r[t] + args.gamma * v_next - v[t]
            last = delta + args.gamma * args.lam * last
            adv[idx[t]] = last
        ret[idx] = adv[idx] + v
    return adv, ret


class VNet(nn.Module):
    def __init__(self, state_dim: int, hidden=(256, 128)):
        super().__init__()
        dims = [state_dim, *hidden]
        layers: list[nn.Module] = []
        for a, b in zip(dims, dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers.append(nn.Linear(dims[-1], 1))
        self.body = nn.Sequential(*layers)

    def forward(self, s):
        return self.body(s).squeeze(1)


def log_probs(policy, s, options, offsets, picks, temperature):
    """Log-probability of each pick, and the entropy, for a batch of choices."""
    counts = offsets[1:] - offsets[:-1]
    seg = torch.repeat_interleave(torch.arange(len(counts)), counts)
    scores = policy(s[seg], options) / temperature
    width = int(counts.max())
    pad = torch.full((len(counts), width), float("-inf"))
    pos = torch.arange(len(seg)) - offsets[:-1][seg]
    pad[seg, pos] = scores
    logp_all = torch.log_softmax(pad, dim=1)
    chosen = logp_all[torch.arange(len(counts)), picks]
    p = logp_all.exp()
    entropy = -(torch.where(torch.isfinite(logp_all), logp_all, torch.zeros(())) * p).sum(1)
    return chosen, entropy


def policy_loss(new_logp, old_logp, advantage, clip: float):
    """The clipped PPO objective, negated: a step down it makes choices with a
    positive advantage likelier, until their probability has moved by `clip`."""
    ratio = torch.exp(new_logp - old_logp)
    return -torch.min(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True, help="DMC weights (version 2 JSON)")
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--max-iters", type=int, default=5_000)
    ap.add_argument("--actors", type=int, default=3)
    ap.add_argument("--matches", type=int, default=4)
    ap.add_argument("--ruleset", default="official", choices=["official", "openguandan", "webgame"])
    ap.add_argument("--max-hands", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--top-k", type=int, default=2,
                    help="options the DMC network proposes per choice (0: all)")
    ap.add_argument("--match-weight", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--value-lr", type=float, default=3e-4)
    ap.add_argument("--checkpoint-every", type=int, default=10)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--proposal", type=Path, default=None,
                    help="the DMC network that proposes options (default: --init itself); to go on "
                         "training a PPO policy such as models/match/ppo2.json, give its own proposal network")
    ap.add_argument("--mix", type=float, default=0.0,
                    help="share of matches against an opponent from --opponents (its choices are not learned from)")
    ap.add_argument("--opponents", default="hard,expert",
                    help="opponents for --mix: hard, expert or danzero (DanZero's published network)")
    ap.add_argument("--state-every", type=int, default=50,
                    help="iterations between saves of the run's full state (state.pt), for --resume")
    ap.add_argument("--resume", action="store_true",
                    help="go on from the run's state.pt; every setting but --max-iters, --hours and "
                         "--resume must be the same as when the run started")
    args = ap.parse_args()
    if not 0 <= args.seed < 100 or args.actors > 10 or args.matches > 100:
        raise SystemExit("seed 0-99, at most 10 actors, 100 matches each")
    if args.max_iters > 5_000 and not (args.seed >= 50 and args.seed * 5_000 + args.max_iters <= 500_000):
        raise SystemExit("a run of more than 5,000 iterations needs a seed from 50 to 99 whose "
                         "ranges it can take: seed * 5,000 + iterations must be at most 500,000")

    state_dim, action_dim = feature_dims()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    run = args.run
    state_path = run / "state.pt"
    loose = ("max_iters", "hours", "resume")
    if args.resume:
        if not state_path.exists():
            raise SystemExit(f"--resume: {state_path} does not exist")
        started = json.loads((run / "config.json").read_text())
        now = json.loads(json.dumps(vars(args), default=str))
        changed = sorted(k for k in set(started) | set(now)
                         if k not in loose and started.get(k) != now.get(k))
        if changed:
            raise SystemExit(f"--resume: settings differ from the run's config.json: {', '.join(changed)}")
    elif state_path.exists():
        raise SystemExit(f"{state_path} exists: give --resume to go on, or use a new --run")
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run / "tmp").mkdir(exist_ok=True)
    if not args.resume:
        (run / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    policy = import_json(args.init)
    if (policy.state_dim, policy.action_dim) != (state_dim, action_dim):
        raise SystemExit("--init network does not match the current features")
    proposal = json.loads(Path(args.proposal or args.init).read_text())
    proposal.pop("proposal", None)
    proposal.pop("top_k", None)
    extra = {"proposal": proposal, "top_k": args.top_k} if args.top_k > 0 else {}
    if proposal.get("partner_pass"):
        extra["partner_pass"] = True  # play with the rule the network was trained with
    extra = extra or None
    value = VNet(state_dim)
    opt_p = torch.optim.Adam(policy.parameters(), lr=args.lr)
    opt_v = torch.optim.Adam(value.parameters(), lr=args.value_lr)
    latest = run / "latest.json"
    log_path = run / "train_log.csv"
    first, matches_done, elapsed = 0, 0, 0.0
    if args.resume:
        state = torch.load(state_path, weights_only=True)
        policy.load_state_dict(state["policy"])
        value.load_state_dict(state["value"])
        opt_p.load_state_dict(state["opt_p"])
        opt_v.load_state_dict(state["opt_v"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        first, matches_done, elapsed = state["iteration"], state["matches"], state["seconds"]
        # keep the log's rows up to the saved iteration, and drop any played after it
        with open(log_path, newline="") as f:
            rows = f.readlines()
        with open(log_path, "w", newline="") as f:
            f.writelines(rows[:first + 1])
        export_json(policy, latest, {"iteration": first, "stage": "ppo",
                                     "temperature": args.temperature} if first else
                    {"iteration": 0, "stage": "ppo"}, extra)
        print(f"resumed at iteration {first}", flush=True)
    else:
        export_json(policy, latest, {"iteration": 0, "stage": "ppo"}, extra)
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["iteration", "matches", "choices", "seconds", "policy_loss",
                                    "value_loss", "entropy", "approx_kl", "clip_frac",
                                    "team0_match_wins", "versus"])
    t_start = time.time() - elapsed
    for it in range(first, args.max_iters):
        if time.time() - t_start > args.hours * 3600:
            break
        procs = []
        for w in range(args.actors):
            out = run / "tmp" / f"ppo_{it:05d}_{w}.bin"
            seed = 1_500_000_000 + args.seed * 5_000_000 + it * 1_000 + w * 100
            cmd = ["node", str(ROOT / "agents" / "matchplay.mjs"), "--weights", str(latest),
                   "--matches", str(args.matches), "--seed", str(seed),
                   "--temperature", str(args.temperature), "--epsilon", "0",
                   "--ruleset", args.ruleset, "--max-hands", str(args.max_hands),
                   "--mix", str(args.mix), "--opponents", args.opponents,
                   "--out", str(out)]
            procs.append((subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True), out))
        parts, wins, versus = [], 0, {}
        for w, (p, out) in enumerate(procs):
            stdout, _ = p.communicate()
            if p.returncode != 0:
                raise SystemExit(f"actor failed: {stdout}")
            stats = json.loads(stdout.strip().splitlines()[-1])
            matches_done += stats["matches"]
            wins += stats["team0Wins"]
            for name, v in stats.get("versus", {}).items():
                tot = versus.setdefault(name, [0, 0])
                tot[0] += v["wins"]
                tot[1] += v["matches"]
            heads, states, options, offsets = read_ppo(out, state_dim, action_dim)
            heads["index"] += w * args.matches  # matches of different actors stay apart
            parts.append((heads, states, options, offsets))
            out.unlink()
        heads = np.concatenate([p[0] for p in parts])
        states = np.concatenate([p[1] for p in parts])
        options = np.concatenate([p[2] for p in parts])
        offsets = np.concatenate([[0]] + [p[3][1:] + sum(len(q[2]) for q in parts[:i])
                                          for i, p in enumerate(parts)])
        s_all = torch.from_numpy(states.astype(np.float32) / 255.0)
        with torch.no_grad():
            v_all = value(s_all).numpy()
        adv, ret = gae(heads, v_all, args)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        old_logp = torch.from_numpy(heads["logp"].astype(np.float32))
        picks = torch.from_numpy(heads["pick"].astype(np.int64))
        adv_t, ret_t = torch.from_numpy(adv), torch.from_numpy(ret)
        n = len(heads)
        p_losses, v_losses, ents, kls, clips = [], [], [], [], []
        for _ in range(args.epochs):
            order = rng.permutation(n)
            for b in range(0, n, args.minibatch):
                idx = order[b:b + args.minibatch]
                starts, ends = offsets[idx], offsets[idx + 1]
                opt_idx = np.concatenate([np.arange(a, e) for a, e in zip(starts, ends)])
                local = torch.from_numpy(np.concatenate([[0], np.cumsum(ends - starts)]))
                o = torch.from_numpy(options[opt_idx].astype(np.float32) / 255.0)
                s = s_all[idx]
                new_logp, ent = log_probs(policy, s, o, local, picks[idx], args.temperature)
                ratio = torch.exp(new_logp - old_logp[idx])
                a = adv_t[idx]
                p_loss = policy_loss(new_logp, old_logp[idx], a, args.clip)
                loss = p_loss - args.entropy * ent.mean()
                opt_p.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt_p.step()
                v_loss = torch.mean((value(s) - ret_t[idx]) ** 2)
                opt_v.zero_grad()
                v_loss.backward()
                opt_v.step()
                p_losses.append(p_loss.item())
                v_losses.append(v_loss.item())
                ents.append(ent.mean().item())
                kls.append((old_logp[idx] - new_logp).mean().item())
                clips.append(((ratio - 1).abs() > args.clip).float().mean().item())
        export_json(policy, latest, {"iteration": it + 1, "stage": "ppo",
                                     "temperature": args.temperature}, extra)
        if (it + 1) % args.checkpoint_every == 0:
            shutil.copy(latest, run / "checkpoints" / f"iter_{it + 1:05d}.json")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([it + 1, matches_done, n, round(time.time() - t_start, 1),
                                    round(np.mean(p_losses), 5), round(np.mean(v_losses), 5),
                                    round(np.mean(ents), 4), round(np.mean(kls), 5),
                                    round(np.mean(clips), 4), wins,
                                    " ".join(f"{k}:{w}/{m}" for k, (w, m) in sorted(versus.items()))])
        if (it + 1) % args.state_every == 0 or it + 1 == args.max_iters:
            tmp = state_path.with_suffix(".tmp")
            torch.save({"iteration": it + 1, "matches": matches_done,
                        "seconds": time.time() - t_start,
                        "policy": policy.state_dict(), "value": value.state_dict(),
                        "opt_p": opt_p.state_dict(), "opt_v": opt_v.state_dict(),
                        "numpy_rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state()}, tmp)
            os.replace(tmp, state_path)
    print("done", matches_done, flush=True)


if __name__ == "__main__":
    main()
