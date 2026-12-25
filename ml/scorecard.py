"""Scorecard: every agent's whole-match results on the step 6 deals, in the numbers that separate agents.

    python ml/scorecard.py [--root results/benchmark] [--out results/benchmark/scorecard]

The nine competition bots are not nine useful opponents. ai5, ai6, ai8 and ai9
lose nearly every match to every agent tested (Expert loses 11 of 1,000 to
ai9, every other agent at most 2); ai1 and ai4 are nearly the same program
(benchmark/README.md, the DanZero follow-up). A win rate pooled over all
nine is therefore mostly a count of easy wins. This table reports instead,
for each agent:

- head to head against DanZero, the strongest agent that can be played;
- the hard bots: ai2, ai3 and ai7 pooled, each with equal weight (1,000
  matches each), the three bots that beat our search and our networks most
  often;
- each hard bot on its own, and ai1 and ai4 as one opponent;
- all nine bots, for comparison with earlier tables.

Every run uses the step 6 seeds (500 deals, each played from both sides), so
every deal pairs across agents. Win rates come with 95% Wilson intervals and
count every finished match; pooled intervals and every difference between two
agents come from a bootstrap over deals within each opponent (20,000
resamples), and a difference uses only the deals where both agents finished
both matches. Each cell's bootstrap has its own seed, taken
from the agent and the column, so a cell does not move when other agents'
files are added or missing. A cell is left empty where the agent
did not play that opponent.

Reads the run files of benchmark/run_step6.sh, run_danzero.sh,
run_replicate.sh, run_budget.sh, run_budget_gate.sh, run_expert.sh,
run_dzsearch.sh, run_training_eval.sh and run_step8_eval.sh; an agent whose
files are missing is left out. Search on DanZero's network played 250 deals
against ai2, so its differences there use those deals only. Writes <out>.md
and <out>-summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import zlib

import numpy as np
from step6_table import boot_pooled, deals, wilson

HARD = ["ai2", "ai3", "ai7"]
ALL = [f"ai{i}" for i in range(1, 10)]

# label, short key, {opponent: path relative to --root}
AGENTS = [
    ("Search on DanZero's network", "dzsearch",
     {"danzero": "dzsearch/dzsearch-danzero.json", "ai2": "dzsearch/dzsearch-ai2.json"}),
    ("DanZero (published network)", "danzero",
     {b: f"danzero/danzero-{b}.json" for b in ALL}),
    ("Search on the network, budget 2,400", "search2400",
     {b: f"budget/search2400-{b}.json" for b in ("ai2", "ai3")}),
    ("Search on the network, budget 1,200 with budget 600's choice rule", "search1200gate",
     {"ai2": "budget/search1200gate-ai2.json"}),
    ("Search on the network, budget 1,200", "search1200",
     {b: f"budget/search1200-{b}.json" for b in ("ai2", "ai3")}),
    ("Search on the network, budget 600 (step 6)", "search",
     {**{b: f"step6/search-{b}.json" for b in ALL}, "danzero": "danzero/search-danzero.json"}),
    ("Search, the step 2 baseline (endgame search over Expert)", "endgame",
     {b: f"expert/search-{b}.json" for b in ("danzero", "ai2", "ai3", "ai7")}),
    ("Expert (web game)", "expert",
     {b: f"expert/expert-{b}.json" for b in ALL + ["danzero"]}),
    ("Network alone, the step 4 run made 10 times as long (analysis round, step 8)", "long",
     {b: f"step8/ppo-10x-{b}.json" for b in ("danzero", "ai2", "ai3", "ai7")}),
    ("Network alone, that run at iteration 14,030", "long14030",
     {b: f"step8/ppo-10x-i14030-{b}.json" for b in ("danzero", "ai2", "ai3", "ai7")}),
    ("Network alone, that run at iteration 2,000", "long2000",
     {b: f"step8/ppo-10x-i2000-{b}.json" for b in ("danzero", "ai2", "ai3", "ai7")}),
    ("Network trained on against itself (analysis round, step 6 control)", "control",
     {b: f"training/control-{b}.json" for b in ("danzero", "ai2", "ai3", "ai7")}),
    ("Network trained on against DanZero and Expert (analysis round, step 6)", "pool",
     {b: f"training/pool-{b}.json" for b in ("danzero", "ai2", "ai3", "ai7")}),
    ("Network alone, PPO seed 13", "ppo13",
     {**{b: f"replicate/ppo13-{b}.json" for b in ALL}, "danzero": "step8/ppo13-danzero.json"}),
    ("Network alone, PPO seed 12", "ppo12",
     {**{b: f"replicate/ppo12-{b}.json" for b in ALL}, "danzero": "step8/ppo12-danzero.json"}),
    ("Network alone (step 4, ppo2)", "network",
     {**{b: f"step6/network-{b}.json" for b in ALL}, "danzero": "danzero/network-danzero.json"}),
]
REFERENCE = "search"


def per_deal(dl: dict) -> dict:
    """{seed: (wins, finished matches)} on deals with both matches finished."""
    return {s: (sum(p), 2) for s, p in dl.items() if None not in p}


def win_cell(dl: dict) -> dict:
    played = [w for p in dl.values() for w in p if w is not None]
    wins, n = int(sum(played)), len(played)
    lo, hi = wilson(wins, n)
    return {"wins": wins, "matches": n, "errors": 2 * len(dl) - n,
            "winRate": wins / n, "ci95": [lo, hi]}


def pooled_cell(dls: list[dict], rng) -> dict:
    """Ratio of totals over opponents, with a bootstrap over deals within each opponent."""
    groups, wins, n = [], 0, 0
    for dl in dls:
        played = [w for p in dl.values() for w in p if w is not None]
        wins += int(sum(played))
        n += len(played)
        groups.append(np.array(
            [(sum(w for w in p if w is not None), sum(w is not None for w in p)) for p in dl.values()],
            float))
    boots = boot_pooled(groups, rng)
    lo, hi = np.percentile(boots[:, 0] / boots[:, 1], [2.5, 97.5])
    return {"wins": wins, "matches": n, "winRate": wins / n, "ci95": [float(lo), float(hi)]}


def paired_cell(a: list[dict], b: list[dict], rng) -> dict:
    """a minus b in points, deal by deal within each opponent, pooled over opponents."""
    groups, deals_used = [], 0
    for da, db in zip(a, b):
        common = sorted(s for s in da if s in db and None not in da[s] and None not in db[s])
        groups.append(np.array([sum(da[s]) - sum(db[s]) for s in common], float))
        deals_used += len(common)
    m = 2 * deals_used
    boots = boot_pooled(groups, rng) / m
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"deals": deals_used, "points": float(sum(g.sum() for g in groups) / m),
            "ci95": [float(lo), float(hi)]}


def cell_rng(agent: str, column: str, kind: str):
    """The bootstrap stream of one cell, seeded by the cell alone."""
    return np.random.default_rng(zlib.crc32(f"{agent}|{column}|{kind}".encode()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="results/benchmark")
    ap.add_argument("--out", default="results/benchmark/scorecard")
    args = ap.parse_args()

    runs: dict = {}
    for label, key, files in AGENTS:
        got = {}
        for opp, rel in files.items():
            path = os.path.join(args.root, rel)
            if os.path.exists(path):
                got[opp] = deals(path)[0]
        if got:
            runs[key] = (label, got)

    columns = [
        ("danzero", "vs DanZero", ["danzero"]),
        ("hard", "Hard bots (ai2, ai3, ai7)", HARD),
        ("ai2", "ai2", ["ai2"]),
        ("ai3", "ai3", ["ai3"]),
        ("ai7", "ai7", ["ai7"]),
        ("ai1+ai4", "ai1 and ai4", ["ai1", "ai4"]),
        ("all9", "All nine bots", ALL),
    ]
    ref = runs[REFERENCE][1]
    rows = []
    for key, (label, got) in runs.items():
        row = {"agent": key, "label": label, "cells": {}, "minusReference": {}}
        for col, _, opps in columns:
            if not all(o in got for o in opps):
                continue
            dls = [got[o] for o in opps]
            row["cells"][col] = win_cell(dls[0]) if len(opps) == 1 else pooled_cell(dls, cell_rng(key, col, "rate"))
            if key != REFERENCE and all(o in ref for o in opps):
                row["minusReference"][col] = paired_cell(dls, [ref[o] for o in opps], cell_rng(key, col, "diff"))
        rows.append(row)

    summary = {"reference": REFERENCE, "columns": [c[0] for c in columns], "agents": rows}
    with open(args.out + "-summary.json", "w") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")

    pct = lambda x: f"{100 * x:.1f}%"
    pts = lambda x: f"{100 * x:+.1f}"
    lines = [
        "Whole matches on the step 6 deals (500 deals, each played from both sides). Win rate with its",
        "95% interval; the hard bots and ai1 and ai4 are pooled with equal weight per bot.",
        "",
        "| Agent | " + " | ".join(c[1] for c in columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for r in rows:
        cells = []
        for col, _, _ in columns:
            c = r["cells"].get(col)
            cells.append("" if c is None else
                         f"{pct(c['winRate'])} ({100 * c['ci95'][0]:.1f} to {100 * c['ci95'][1]:.1f})")
        lines.append(f"| {r['label']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Difference from {runs[REFERENCE][0].lower()}, in points, paired by deal (95% interval):",
        "",
        "| Agent | " + " | ".join(c[1] for c in columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for r in rows:
        if r["agent"] == REFERENCE:
            continue
        cells = []
        for col, _, _ in columns:
            d = r["minusReference"].get(col)
            cells.append("" if d is None else
                         f"{pts(d['points'])} ({pts(d['ci95'][0])} to {pts(d['ci95'][1])})")
        lines.append(f"| {r['label']} | " + " | ".join(cells) + " |")
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
