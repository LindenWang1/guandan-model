"""Search budget table: the step 5 search with 600, 1,200 and 2,400 simulated moves per choice against ai2 and ai3.

    python ml/budget_table.py [--dir results/benchmark/budget] [--step6 results/benchmark/step6]
                              [--out results/benchmark/budget]

Reads search1200-aiN.json and search2400-aiN.json (benchmark/run_budget.sh)
and, for budget 600 and the network alone, results/benchmark/step6/search-aiN.json
and network-aiN.json. All are on the step 6 seeds, so every deal is played by
every budget from both sides. For each bot and budget: wins with a 95% Wilson
interval, the paired difference from budget 600 deal by deal with an interval
from a bootstrap over deals (20,000 resamples, fixed seed; a deal is left out
if either match on it errored), and the search's own counts: the share of
choices searched, the share of searches stopped because the budget could not
fit the minimum number of guessed deals (the network's pick then stands), the
share where search changed the network's pick, and milliseconds per searched
choice. The milliseconds depend on what else the machine was running.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from step6_table import REPS, deals, wilson

BOTS = ("ai2", "ai3")
BUDGETS = (600, 1200, 2400)


def load(args: argparse.Namespace, budget: int | None, bot: str) -> tuple[dict, dict]:
    if budget is None:
        return deals(os.path.join(args.step6, f"network-{bot}.json"))
    if budget == 600:
        return deals(os.path.join(args.step6, f"search-{bot}.json"))
    return deals(os.path.join(args.dir, f"search{budget}-{bot}.json"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default="results/benchmark/budget")
    ap.add_argument("--step6", default="results/benchmark/step6")
    ap.add_argument("--out", default="results/benchmark/budget")
    args = ap.parse_args()
    rng = np.random.default_rng(1)

    rows = []
    for bot in BOTS:
        base, _ = load(args, 600, bot)
        for budget in (None, *BUDGETS):
            dl, d = load(args, budget, bot)
            s = d["summary"][0]
            if budget is not None and f"budget={budget}," not in s["agent"]:
                raise SystemExit(f"{bot} budget {budget}: file holds {s['agent']}")
            played = [w for pair in dl.values() for w in pair if w is not None]
            wins, n = int(sum(played)), len(played)
            lo, hi = wilson(wins, n)
            row = {
                "bot": bot,
                "budget": budget,
                "agent": s["agent"],
                "deals": len(dl),
                "matches": n,
                "errors": 2 * len(dl) - n,
                "wins": wins,
                "winRate": wins / n,
                "ci95": [lo, hi],
                "meanHands": s["meanHands"],
            }
            if budget != 600:
                common = sorted(
                    x
                    for x in dl
                    if x in base and None not in dl[x] and None not in base[x]
                )
                diff = np.array([sum(dl[x]) - sum(base[x]) for x in common], float)
                m = 2 * len(common)
                boots = diff[rng.integers(0, len(diff), (REPS, len(diff)))].sum(1) / m
                blo, bhi = np.percentile(boots, [2.5, 97.5])
                row["minus600"] = {
                    "deals": len(common),
                    "points": float(diff.sum() / m),
                    "ci95": [float(blo), float(bhi)],
                }
            q = s["ourSeats"].get("search")
            if q:
                row["search"] = {
                    "choices": q["decisions"],
                    "searched": q["searched"],
                    "searchedShare": q["searched"] / q["decisions"],
                    "stoppedEarlyShare": q["tooLong"] / q["searched"],
                    "switchedShare": q["switched"] / q["searched"],
                    "msPerSearched": q["ms"] / q["searched"],
                    "maxMs": q["maxMs"],
                }
            rows.append(row)

    with open(args.out + "-summary.json", "w") as f:
        json.dump({"rows": rows}, f, indent=1)
        f.write("\n")
    pct = lambda x: f"{100 * x:.1f}%"
    lines = [
        "| Bot | Budget | Wins | 95% interval | Minus budget 600, points | 95% interval | Searched | Stopped early | Changed the pick | ms per searched choice |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        name = "network alone" if r["budget"] is None else f"{r['budget']:,}"
        g = r.get("minus600")
        gtxt = (
            f"{100 * g['points']:+.1f} | {100 * g['ci95'][0]:+.1f} to {100 * g['ci95'][1]:+.1f}"
            if g
            else "reference | "
        )
        q = r.get("search")
        qtxt = (
            f"{pct(q['searchedShare'])} | {pct(q['stoppedEarlyShare'])} | {pct(q['switchedShare'])} | {q['msPerSearched']:.0f}"
            if q
            else " | | | "
        )
        lines.append(
            f"| {r['bot']} | {name} | {r['wins']}/{r['matches']} = {pct(r['winRate'])} | "
            f"{100 * r['ci95'][0]:.1f} to {100 * r['ci95'][1]:.1f} | {gtxt} | {qtxt} |"
        )
    text = "\n".join(lines) + "\n"
    with open(args.out + ".md", "w") as f:
        f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
