"""The practice hands behind the agents of ml/DEEP.md, as one table.

    python ml/practice_table.py [--out results/tuning/deep/practice.md]

Each file of results/tuning/deep/practice holds single hands against DanZero's
published network (agents/duel.mjs): one line per deal, played from both sides
at a random level, without tribute. The table gives each version's net levels
per hand with its standard error, and its difference from the version it was
compared with, paired over the deals both played.

Left out of the table: s-D128.jsonl, search over the second round's Expert
against that Expert itself, not against DanZero, on deals 797001 to 797150
(+0.57 levels per hand, standard error 0.11); c8.jsonl and E-c40.jsonl, with 8
and 40 candidates instead of 20, stopped after a few dozen deals. E-inf was
stopped early too, so it misses some deals near the end of its range.
E-T128-old and E-T128b1-old are the runs that chose deep search. An earlier
version of the code played them (+0.78 and +0.86), and they do not replay deal for deal
with the committed one, so the table has new runs of the two on the same
deals, made on December 26.

These deals chose the final agent, so its own margin here is not a clean
estimate; the matches of benchmark/deep-preregistration.md and
refined-preregistration.md are.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# file, what it is, the version it is compared with
ROWS = [
    ("expert", "Expert, the web game's own numbers", None),
    ("es2", "Endgame search 2 (16 deals, last 20 cards)", "expert"),
    ("es2-w64", "Endgame search 2 with 64 deals", "es2"),
    ("base-wA", "Expert tuned, first round, 30 of 39 generations", "expert"),
    ("base-wC", "Expert tuned, second round, 31 generations", "base-wA"),
    ("base-wD", "Expert tuned, second round, 55 generations", "base-wC"),
    ("base-wE", "**Tuned Expert**: third round, 53 generations", "base-wD"),
    ("w128", "Compiled search over the plain Expert, 128 deals", "expert"),
    ("w512", "Compiled search over the plain Expert, 512 deals", "w128"),
    ("wA-w128", "Search over the first round's Expert", "w128"),
    ("wC-w128", "Search over the second round's, 31 generations", "w128"),
    ("D128", "Search over the second round's, 55 generations", "w128"),
    ("E-w128", "Search over the tuned Expert, leaving its pick at 1 standard error", "base-wE"),
    ("E-z0", "Search over the tuned Expert, leaving its pick for any higher mean", "E-w128"),
    ("E-z2", "Search over the tuned Expert, leaving its pick at 2 standard errors", "E-w128"),
    ("E-m2", "Search over the tuned Expert, leaving its pick at 1 standard error and 0.2 levels", "E-w128"),
    ("E-w512z2", "Search over the tuned Expert, leaving its pick at 2 standard errors, 512 deals", "E-z2"),
    ("E-inf", "Deals weighed by the plays, weights as they come, at 1 standard error", "E-w128"),
    ("E-T128", "Deals weighed by the plays, weights evened out, at 2 standard errors", "E-z2"),
    ("E-T128b1", "**Deep search**: the same with the new hand-guessing model", "E-T128"),
    ("net-1", "A small network over the tuned Expert, first training round, no search", "base-wE"),
    ("net-2", "The network after the second training round", "net-1"),
    ("net-3", "The network after the third round, with more inputs", "net-2"),
    ("net-4", "The network after the fourth round", "net-3"),
    ("net-5", "**Refined Expert**: fifth round", "net-4"),
    ("net-3-search", "Search over the third round's, with deep search's hand-guessing model", "E-T128b1"),
    ("refined-128", "**Refined search**: over the fifth round's, with a hand-guessing model of its own", "E-T128b1"),
    ("refined-256", "Refined search with 256 deals", "refined-128"),
]


def load(folder: Path, name: str) -> dict[int, float]:
    rows = [json.loads(l) for l in (folder / f"{name}.jsonl").read_text().splitlines() if l.strip()]
    return {r["deal"]: sum(r["nets"]) / 2 for r in rows}


def mean_se(x) -> tuple[float, float]:
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--folder", type=Path, default=ROOT / "results/tuning/deep/practice")
    ap.add_argument("--out", type=Path, default=ROOT / "results/tuning/deep/practice.md")
    args = ap.parse_args()
    data = {n: load(args.folder, n) for n, _, _ in ROWS}
    names = {n: label for n, label, _ in ROWS}
    lines = ["Single practice hands against DanZero's published network, net levels per hand (standard error).",
             "Written by ml/practice_table.py, which says what these numbers are and are not, and which runs are left out.", "",
             "| Version | Deals | Against DanZero | Minus | Paired difference |", "|---|---:|---|---|---|"]
    for n, label, base in ROWS:
        m, s = mean_se(list(data[n].values()))
        row = f"| {label} | {len(data[n])} | {m:+.2f} ({s:.2f}) | "
        if base:
            both = sorted(set(data[n]) & set(data[base]))
            dm, ds = mean_se([data[n][d] - data[base][d] for d in both])
            row += f"{names[base].replace('*', '')} | {dm:+.2f} ({ds:.2f}) over {len(both)} |"
        else:
            row += "| |"
        lines.append(row)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
