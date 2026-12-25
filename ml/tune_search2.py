"""Compares the endgame search's settings on the tuning deals, deal by deal.

    python ml/tune_search2.py [--dir results/tuning/search2]

Every version of ml/tune_search2.sh played Expert on the same 400 deals. Prints
each version's net levels per hand and its difference from the published search
and from the best version, with the standard error of the paired difference, and
the version that the rule in benchmark/search2-preregistration.md takes. Writes
summary.md beside the files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ORDER = ["old", "learned-gate-12", "learned-12", "learned-20", "learned-27", "facts-20", "shuffle-20"]
LABEL = {"old": "Published search (shuffled hands, from 12 cards)", "learned-gate-12": "Learned hands, published gate, 12 cards",
         "learned-12": "Learned hands, lighter gate, 12 cards", "learned-20": "Learned hands, lighter gate, 20 cards",
         "learned-27": "Learned hands, lighter gate, 27 cards", "facts-20": "Uniform hands that keep the known facts, lighter gate, 20 cards",
         "shuffle-20": "Shuffled hands, lighter gate, 20 cards"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default="results/tuning/search2")
    d = Path(ap.parse_args().dir)
    scores = {k: {r["deal"]: r["score"] for r in json.loads((d / f"{k}.json").read_text())["rows"]}
              for k in ORDER if (d / f"{k}.json").exists()}
    deals = sorted(scores["old"])
    x = {k: np.array([v[s] for s in deals]) for k, v in scores.items()}

    def diff(a: str, b: str) -> tuple[float, float]:
        y = x[a] - x[b]
        return float(y.mean()), float(y.std(ddof=1) / len(y) ** 0.5)

    show = lambda t: "" if t[1] == 0 else f"{t[0]:+.2f} ± {t[1]:.2f}"
    learned = [k for k in ("learned-12", "learned-20", "learned-27") if k in x]
    best = max(learned, key=lambda k: x[k].mean())
    chosen = next(k for k in learned if k == best or diff(best, k)[0] <= diff(best, k)[1])
    lines = [f"Net levels per hand against Expert on {len(deals)} tuning deals at random levels, both sides; differences paired by",
             "deal, plus or minus one standard error.", "", "| Version | Levels per hand | Minus the published search | Minus the best |",
             "|---|---:|---:|---:|"]
    lines += [f"| {LABEL[k]} | {x[k].mean():+.2f} | {show(diff(k, 'old'))} | {show(diff(k, best))} |" for k in x]
    lines += ["", f"The rule fixed before the last of these were played takes: {LABEL[chosen][0].lower() + LABEL[chosen][1:]}."]
    (d / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
