"""Replicate results table: two more training runs of the step 4 recipe against the 9 bots.

    python ml/replicate_table.py [--dir results/benchmark/replicate] [--step6 results/benchmark/step6]
                                 [--out results/benchmark/replicate]

Reads the per-run results of benchmark/run.mjs written by
benchmark/run_replicate.sh: ppo12-aiN.json and ppo13-aiN.json, the networks of
the two replicate runs (models/replicate/, ml/MATCHES.md) against bot aiN.
Writes <out>.md (the table) and <out>-summary.json (every number).

All runs use the step 6 seeds, so on every deal the replicates and the step 4
network (results/benchmark/step6/network-aiN.json) played the same cards
against the same bot from both sides. Per bot: each network's wins with a 95%
Wilson interval, and each replicate's paired difference from the step 4
network, deal by deal, with an interval from a bootstrap over deals (20,000
resamples, fixed seed). A deal is left out of a paired comparison if either
match on it errored. Pooled over the bots as in ml/step6_table.py: ratio of
totals, bootstrap within each bot.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from danzero_table import cell, paired, per_deal
from step6_table import boot_pooled, deals

BOTS = [f"ai{i}" for i in range(1, 10)]
RUNS = ("ppo12", "ppo13")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default="results/benchmark/replicate")
    ap.add_argument("--step6", default="results/benchmark/step6")
    ap.add_argument("--out", default="results/benchmark/replicate")
    args = ap.parse_args()
    rng = np.random.default_rng(2)

    base = {b: deals(os.path.join(args.step6, f"network-{b}.json")) for b in BOTS}
    reps = {
        r: {b: deals(os.path.join(args.dir, f"{r}-{b}.json")) for b in BOTS}
        for r in RUNS
    }
    rows = []
    groups = {"ppo2": [], **{r: [] for r in RUNS}}
    diffs = {r: [] for r in RUNS}
    for b in BOTS:
        row = {"bot": b, "ppo2": cell(*base[b])}
        groups["ppo2"].append(per_deal(base[b][0]))
        for r in RUNS:
            row[r] = cell(*reps[r][b])
            if row[r]["agent"] != f"neural2:models/replicate/{r}.json":
                raise SystemExit(f"{r}-{b}.json holds {row[r]['agent']}")
            groups[r].append(per_deal(reps[r][b][0]))
            row[f"{r}MinusPpo2"], diff = paired(reps[r][b][0], base[b][0], rng)
            diffs[r].append(diff)
        rows.append(row)

    pooled: dict = {}
    for a, g in groups.items():
        wins = sum(r[a]["wins"] for r in rows)
        n = sum(r[a]["matches"] for r in rows)
        boots = boot_pooled(g, rng)
        lo, hi = np.percentile(boots[:, 0] / boots[:, 1], [2.5, 97.5])
        pooled[a] = {
            "wins": wins,
            "matches": n,
            "winRate": wins / n,
            "ci95": [float(lo), float(hi)],
        }
    for r, g in diffs.items():
        m = sum(2 * len(x) for x in g)
        boots = boot_pooled(g, rng) / m
        lo, hi = np.percentile(boots, [2.5, 97.5])
        pooled[f"{r}MinusPpo2"] = {
            "points": float(sum(x.sum() for x in g) / m),
            "ci95": [float(lo), float(hi)],
        }

    summary = {"bots": rows, "pooled": pooled}
    with open(args.out + "-summary.json", "w") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")

    pct = lambda x: f"{100 * x:.1f}%"
    ci = lambda c: f"{100 * c[0]:.1f} to {100 * c[1]:.1f}"
    pts = lambda d: (
        f"{100 * d['points']:+.1f} ({100 * d['ci95'][0]:+.1f} to {100 * d['ci95'][1]:+.1f})"
    )
    lines = [
        "| Bot | Step 4 network | Replicate 12 | 12 minus step 4, points | Replicate 13 | 13 minus step 4, points |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows + [{"bot": "All 9", **pooled}]:
        a, p, q = row["ppo2"], row["ppo12"], row["ppo13"]
        lines.append(
            f"| {row['bot']} | {a['wins']}/{a['matches']} = {pct(a['winRate'])} ({ci(a['ci95'])}) | "
            f"{p['wins']}/{p['matches']} = {pct(p['winRate'])} ({ci(p['ci95'])}) | {pts(row['ppo12MinusPpo2'])} | "
            f"{q['wins']}/{q['matches']} = {pct(q['winRate'])} ({ci(q['ci95'])}) | {pts(row['ppo13MinusPpo2'])} |"
        )
    text = "\n".join(lines) + "\n"
    with open(args.out + ".md", "w") as f:
        f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
