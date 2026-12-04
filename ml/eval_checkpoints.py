"""Learning curve: every saved checkpoint of a training run against built-in AIs.

    python ml/eval_checkpoints.py --run runs/selfplay-v1 --deals 200 --every 50

Uses deals 200001.. (never used for training or for the final evaluation) and
writes <run>/learning_curve.csv: iteration, hands trained, opponent, win rate,
net levels per hand and their 95% confidence intervals.

Phase 2 scores each checkpoint with the take-over rule it was trained with, on
its own deals and into its own file (PHASE2.md):

    python ml/eval_checkpoints.py --run runs/selfplay-v2c --agent neural-finish:3 \
        --first 600201 --every 25 --opponents hard --out-name phase2_choice.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_match(a: str, b: str, deals: int, first: int, workers: int, out: Path) -> dict:
    subprocess.run(
        ["node", str(ROOT / "agents" / "tournament.mjs"), a, b, "--deals", str(deals),
         "--first", str(first), "--workers", str(workers), "--out", str(out)],
        check=True, capture_output=True, text=True,
    )
    return json.loads(out.read_text())["summary"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--deals", type=int, default=200)
    ap.add_argument("--first", type=int, default=200001)
    ap.add_argument("--every", type=int, default=50, help="evaluate every n-th iteration")
    ap.add_argument("--opponents", default="normal,hard,expert")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--agent", default="neural",
                    help="agent kind for the network: neural, neural-pass or neural-finish:<k>")
    ap.add_argument("--out-name", default="learning_curve.csv")
    args = ap.parse_args()

    ckpts = sorted((args.run / "checkpoints").glob("iter_*.json"))
    iters = {int(re.findall(r"\d+", p.stem)[0]): p for p in ckpts}
    last = max(iters)
    chosen = [i for i in sorted(iters) if i % args.every == 0 or i == last]
    out_csv = args.run / args.out_name
    done = set()
    if out_csv.exists():
        with open(out_csv) as f:
            done = {(int(r["iteration"]), r["opponent"]) for r in csv.DictReader(f)}
    else:
        with open(out_csv, "w", newline="") as f:
            csv.writer(f).writerow(["iteration", "hands_trained", "opponent", "deals", "win_rate",
                                    "win_lo", "win_hi", "net_levels", "net_lo", "net_hi"])
    tmp = args.run / ("eval_tmp" if args.out_name == "learning_curve.csv" else f"eval_tmp_{Path(args.out_name).stem}")
    tmp.mkdir(exist_ok=True)
    for it in chosen:
        meta = json.loads(iters[it].read_text())["meta"]
        for opp in args.opponents.split(","):
            if (it, opp) in done:
                continue
            s = run_match(f"{args.agent}:{iters[it]}", opp, args.deals, args.first, args.workers,
                          tmp / f"{it}_{opp}.json")
            with open(out_csv, "a", newline="") as f:
                csv.writer(f).writerow([it, meta.get("hands", 0), opp, s["deals"],
                                        round(s["winRate"], 4), round(s["winRateCI"][0], 4),
                                        round(s["winRateCI"][1], 4), round(s["netLevelsPerHand"], 4),
                                        round(s["netLevelsCI"][0], 4), round(s["netLevelsCI"][1], 4)])
            print(it, opp, f"{s['winRate']:.3f}", f"{s['netLevelsPerHand']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
