"""DanZero results table: the published DanZero network against the 9 bots, our agents against DanZero.

    python ml/danzero_table.py [--dir results/benchmark/danzero] [--step6 results/benchmark/step6]
                               [--out results/benchmark/danzero]

Reads the per-run results of benchmark/run.mjs written by benchmark/run_danzero.sh:
danzero-aiN.json (DanZero against bot aiN), network-danzero.json and
search-danzero.json (the step 4 network alone and the step 5 search against
DanZero). Writes <out>.md (the tables) and <out>-summary.json (every number).

All runs use the step 6 seeds, so on every deal DanZero and our two agents
played the same cards against the same bot from both sides. Per bot: DanZero's
wins with a 95% Wilson interval, and the paired difference from our search and
from our network alone (results/benchmark/step6/*-aiN.json), deal by deal, with
an interval from a bootstrap over deals (20,000 resamples, fixed seed). A deal
is left out of a paired comparison if either match on it errored. Pooled over
the bots as in ml/step6_table.py: ratio of totals, bootstrap within each bot.
The published column is DanZero's Table I (arXiv 2210.17087) against the eight
bots it calls baseline1 to baseline8; that baselineN is our aiN is likely but
not stated in the paper, and its rules and bot versions differ from ours.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from step6_table import REPS, boot_pooled, deals, wilson

BOTS = [f"ai{i}" for i in range(1, 10)]
# DanZero (arXiv 2210.17087, Table I): win rate of DanZero against baselineN, 1,000 episodes each.
PUBLISHED = {
    "ai1": 90.12,
    "ai2": 82.61,
    "ai3": 100.0,
    "ai4": 87.45,
    "ai5": 100.0,
    "ai6": 100.0,
    "ai7": 100.0,
    "ai8": 100.0,
}


def cell(dl: dict, d: dict) -> dict:
    played = [w for pair in dl.values() for w in pair if w is not None]
    wins, n = int(sum(played)), len(played)
    lo, hi = wilson(wins, n)
    s = d["summary"][0]
    return {
        "agent": s["agent"],
        "opponent": s["opponent"],
        "deals": len(dl),
        "matches": n,
        "errors": 2 * len(dl) - n,
        "wins": wins,
        "winRate": wins / n if n else 0.0,
        "ci95": [lo, hi],
        "meanHands": s["meanHands"],
    }


def per_deal(dl: dict) -> np.ndarray:
    return np.array(
        [
            (sum(w for w in p if w is not None), sum(w is not None for w in p))
            for p in dl.values()
        ],
        float,
    )


def hands_won(d: dict) -> tuple[int, int]:
    """Hands played and hands won by our team in a result file's finished matches."""
    n = won = 0
    for m in d["matches"]:
        if m.get("error") or m.get("winner") is None:
            continue
        ours = 0 if m["id"].rsplit("side ", 1)[1] == "A" else 1
        for h in m["hands"]:
            n += 1
            won += h["winner"] == ours
    return n, won


def paired(a: dict, b: dict, rng: np.random.Generator) -> tuple[dict, np.ndarray]:
    """a minus b, deal by deal, on deals neither errored."""
    common = sorted(s for s in a if s in b and None not in a[s] and None not in b[s])
    diff = np.array([sum(a[s]) - sum(b[s]) for s in common], float)
    n = 2 * len(common)
    boots = diff[rng.integers(0, len(diff), (REPS, len(diff)))].sum(1) / n
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "deals": len(common),
        "points": float(diff.sum() / n),
        "ci95": [float(lo), float(hi)],
    }, diff


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default="results/benchmark/danzero")
    ap.add_argument("--step6", default="results/benchmark/step6")
    ap.add_argument("--out", default="results/benchmark/danzero")
    args = ap.parse_args()
    rng = np.random.default_rng(1)

    dz = {b: deals(os.path.join(args.dir, f"danzero-{b}.json")) for b in BOTS}
    ours = {
        a: {b: deals(os.path.join(args.step6, f"{a}-{b}.json")) for b in BOTS}
        for a in ("search", "network")
    }
    rows, groups, diffs = (
        [],
        {"danzero": [], "search": [], "network": []},
        {"search": [], "network": []},
    )
    for b in BOTS:
        row = {"bot": b, "danzero": cell(*dz[b]), "published": PUBLISHED.get(b)}
        groups["danzero"].append(per_deal(dz[b][0]))
        for a in ("search", "network"):
            row[a] = cell(*ours[a][b])
            groups[a].append(per_deal(ours[a][b][0]))
            row[f"{a}MinusDanzero"], diff = paired(ours[a][b][0], dz[b][0], rng)
            diffs[a].append(diff)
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
    for a, g in diffs.items():
        m = sum(2 * len(x) for x in g)
        boots = boot_pooled(g, rng) / m
        lo, hi = np.percentile(boots, [2.5, 97.5])
        pooled[f"{a}MinusDanzero"] = {
            "points": float(sum(x.sum() for x in g) / m),
            "ci95": [float(lo), float(hi)],
        }

    head, headDeals = {}, {}
    for a in ("network", "search"):
        dl, d = deals(os.path.join(args.dir, f"{a}-danzero.json"))
        headDeals[a] = dl
        head[a] = cell(dl, d)
        x = per_deal(dl)
        both = int((x[:, 0] == 2).sum())
        head[a]["dealsWonBothSides"] = both
        head[a]["dealsLostBothSides"] = int(((x[:, 0] == 0) & (x[:, 1] == 2)).sum())
        head[a]["hands"], head[a]["handsWon"] = hands_won(d)
    head["searchMinusNetwork"], _ = paired(
        headDeals["search"], headDeals["network"], rng
    )

    summary = {"bots": rows, "pooled": pooled, "headToHead": head}
    with open(args.out + "-summary.json", "w") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")

    pct = lambda x: f"{100 * x:.1f}%"
    ci = lambda c: f"{100 * c[0]:.1f} to {100 * c[1]:.1f}"
    pts = lambda x: f"{100 * x:+.1f}"
    lines = [
        "| Bot | DanZero wins | 95% interval | Published | Our search | Search minus DanZero, points | 95% interval | Our network alone | Network minus DanZero, points | 95% interval |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        z, s, w = r["danzero"], r["search"], r["network"]
        gs, gw = r["searchMinusDanzero"], r["networkMinusDanzero"]
        pub = f"{r['published']:.2f}%" if r["published"] is not None else "not tested"
        lines.append(
            f"| {r['bot']} | {z['wins']}/{z['matches']} = {pct(z['winRate'])} | {ci(z['ci95'])} | {pub} | "
            f"{pct(s['winRate'])} | {pts(gs['points'])} | {pts(gs['ci95'][0])} to {pts(gs['ci95'][1])} | "
            f"{pct(w['winRate'])} | {pts(gw['points'])} | {pts(gw['ci95'][0])} to {pts(gw['ci95'][1])} |"
        )
    z, s, w = pooled["danzero"], pooled["search"], pooled["network"]
    gs, gw = pooled["searchMinusDanzero"], pooled["networkMinusDanzero"]
    lines.append(
        f"| All 9 | {z['wins']}/{z['matches']} = {pct(z['winRate'])} | {ci(z['ci95'])} | | "
        f"{pct(s['winRate'])} | {pts(gs['points'])} | {pts(gs['ci95'][0])} to {pts(gs['ci95'][1])} | "
        f"{pct(w['winRate'])} | {pts(gw['points'])} | {pts(gw['ci95'][0])} to {pts(gw['ci95'][1])} |"
    )
    lines += [
        "",
        "| Our agent | Against | Wins | 95% interval | Deals won from both sides | Deals lost from both sides |",
        "|---|---|---|---|---|---|",
    ]
    for a, label in (("network", "Network alone"), ("search", "Search")):
        h = head[a]
        lines.append(
            f"| {label} | DanZero | {h['wins']}/{h['matches']} = {pct(h['winRate'])} | {ci(h['ci95'])} | "
            f"{h['dealsWonBothSides']} of {h['deals']} | {h['dealsLostBothSides']} of {h['deals']} |"
        )
    h = head["searchMinusNetwork"]
    lines += [
        "",
        (
            f"Search minus the network alone against DanZero, paired by deal: {pts(h['points'])} points "
            f"({pts(h['ci95'][0])} to {pts(h['ci95'][1])}, {h['deals']} deals). Hands won: network "
            f"{head['network']['handsWon']}/{head['network']['hands']} = "
            f"{pct(head['network']['handsWon'] / head['network']['hands'])}, search "
            f"{head['search']['handsWon']}/{head['search']['hands']} = "
            f"{pct(head['search']['handsWon'] / head['search']['hands'])}."
        ),
    ]
    text = "\n".join(lines) + "\n"
    with open(args.out + ".md", "w") as f:
        f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
