"""The comparisons the README relies on, tested together.

    python ml/claims.py [--root results/benchmark] [--out results/benchmark/claims]

Every comparison here is between two agents on the step 6 deals, paired by
deal (ml/stats.py). Many were made on the same 500 deals, most of them chosen
after earlier results were seen, so a 95% interval that misses 0 is weaker
evidence than it looks. The table gives Holm's adjusted p-value over all of
them: a comparison with an adjusted p below 0.05 is called clear, the others
suggestive at most. Head to head against DanZero, the question is instead whether an agent wins more
than half its matches. The step 8 primary and the main comparisons of the plans of December 25 and 26, 2026
were fixed before their runs and are tested on their own, outside the family.

It also gives each difference in Elo, because points shrink near 0% and 100%:
going from 2% to 4% is a larger step than from 50% to 52%.

The last table compares training recipes, with an interval over training
runs beside the one over deals, since a rerun of a recipe gives another
network. Writes <out>.md and <out>-summary.json.
"""

from __future__ import annotations

import argparse
import json
import os

from scorecard import AGENTS, HARD
from stats import deals, elo, holm, new_run_interval, paired_diff, pooled_rate

DZ = ["danzero"]
# (agent, compared with, opponents)
FAMILY = [
    ("search", "network", ["ai2"]), ("search", "network", ["ai3"]), ("search", "network", ["ai7"]),
    ("search", "network", DZ),
    ("search1200", "search", ["ai2"]), ("search1200", "search", ["ai3"]),
    ("search2400", "search", ["ai2"]), ("search2400", "search", ["ai3"]),
    ("search1200gate", "search", ["ai2"]), ("search1200gate", "search1200", ["ai2"]),
    ("endgame", "expert", HARD), ("endgame", "expert", DZ),
    ("endgame", "search", HARD), ("endgame", "search", DZ),
    ("endgame", "long", HARD), ("endgame", "long", DZ),
    ("endgame", "search2400", ["ai2", "ai3"]),
    ("expert", "search", HARD), ("expert", "network", HARD),
    ("long", "search", HARD), ("long", "search", DZ),
    ("pool", "control", HARD), ("control", "network", HARD),
    ("dzsearch", "danzero", ["ai2"]),
    ("danzero", "endgame", HARD), ("danzero", "long", HARD),
    ("search2", "expertplanned", HARD), ("search2", "expertplanned", DZ), ("danzero", "search2", HARD),
    ("expertplanned", "long", HARD), ("expertplanned", "endgame", HARD),
    ("search2", "endgame", DZ), ("expertplanned", "expert", DZ),
    ("search10x", "long", DZ), ("search10x", "endgame", DZ),
    ("tuned", "danzero", HARD), ("deep", "tuned", HARD), ("deep", "tuned", DZ),
    ("deep", "search2", HARD), ("deep", "search2", DZ),
    ("refined", "danzero", HARD), ("refined", "tuned", HARD), ("refined", "deep", HARD),
    ("refinedsearch", "deep", HARD), ("refinedsearch", "danzero", HARD), ("refinedsearch", "refined", DZ),
    *[(a, b, [o]) for a, b in (("search2", "endgame"), ("expertplanned", "expert"), ("search10x", "long")) for o in HARD],
]
# Main comparisons of the plans in benchmark/: search2-, search10x- and deep-preregistration.md (refined-preregistration.md: REFINED).
PLANNED = [
    ("deep", "danzero", HARD),
    ("search2", "endgame", HARD), ("expertplanned", "expert", HARD),
    ("search10x", "long", HARD), ("search10x", "endgame", HARD),
]
# Agents whose plan asks whether they win more than half their matches against DanZero.
HEAD = ["refinedsearch", "refined", "deep", "tuned"]
# The three main outcomes of refined-preregistration.md, corrected among themselves:
# a win rate against DanZero above one half, and two differences on DanZero.
REFINED = [("refined", None, DZ), ("refined", "tuned", DZ), ("refinedsearch", "deep", DZ)]
STEP4 = ["network", "ppo12", "ppo13"]


def load(root: str) -> tuple[dict, dict]:
    runs, labels = {}, {}
    for label, key, files in AGENTS:
        labels[key] = label
        runs[key] = {o: deals(os.path.join(root, p)) for o, p in files.items() if os.path.exists(os.path.join(root, p))}
    return runs, labels


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="results/benchmark")
    ap.add_argument("--out", default="results/benchmark/claims")
    args = ap.parse_args()
    runs, labels = load(args.root)

    def rate(key: str, opps: list[str]) -> float:
        won = [w for o in opps for d in runs[key][o].values() for w in d if w is not None]
        return sum(won) / len(won)

    def compare(a: str, b: str, opps: list[str]) -> dict:
        # Rates and Elo on the deals both agents finished, like the difference.
        d = paired_diff([runs[a][o] for o in opps], [runs[b][o] for o in opps], f"{a} minus {b}, {'+'.join(opps)}")
        return {"agent": a, "against": b, "opponents": opps, "elo": elo(d["rates"][0]) - elo(d["rates"][1]), **d}

    ready = lambda c: all(o in runs[k] for k in c[:2] for o in c[2])
    planned = [compare(*c) for c in PLANNED if ready(c)]
    head = [{"agent": k, **pooled_rate([runs[k]["danzero"]], f"{k} against danzero")} for k in HEAD if "danzero" in runs.get(k, {})]
    rows = [compare(*c) for c in FAMILY if ready(c)]
    for r, q in zip(rows, holm([r["p"] for r in rows])):
        r["holm"] = q
        r["clear"] = q < 0.05

    refined = []
    if all(DZ[0] in runs.get(k, {}) for c in REFINED for k in c[:2] if k):
        for a, b, opps in REFINED:
            r = compare(a, b, opps) if b else {"agent": a, "against": None, "opponents": opps}
            if not b:
                x = next(h for h in head if h["agent"] == a)
                r |= {"deals": x["matches"] // 2, "points": x["winRate"] - 0.5, "ci95": [v - 0.5 for v in x["ci95"]], "elo": elo(x["winRate"]), "p": x["pEven"]}
            refined.append(r)
        for r, q in zip(refined, holm([r["p"] for r in refined])):
            r["holm"] = q

    # Training recipes: every run of each, on the hard bots pooled.
    arms = [("The step 4 recipe run 10 times as long, against the step 4 recipe", [k for k in runs if k.startswith("long") and k in LONG_RUNS and all(o in runs[k] for o in HARD)], STEP4),
            ("Trained on against DanZero and Expert, against self-play for as long", ["pool"], ["control"])]
    recipes = []
    for label, new, old in arms:
        if not new:
            continue
        hard = lambda k: rate(k, HARD)
        per_run = {k: paired_diff([runs[k][o] for o in HARD], [[runs[x][o] for o in HARD] for x in old], f"{k} minus {'+'.join(old)}") for k in new}
        entry = {"label": label, "new": {k: hard(k) for k in new}, "old": {k: hard(k) for k in old}, "overDeals": per_run}
        if len(new) + len(old) > 2 and len(old) > 1:
            entry["overRuns"] = new_run_interval([hard(k) for k in new], [hard(k) for k in old])
        recipes.append(entry)

    with open(args.out + "-summary.json", "w") as f:
        json.dump({"head": head, "planned": planned, "refined": refined, "family": rows, "recipes": recipes}, f, indent=1)
        f.write("\n")

    pts = lambda x: f"{100 * x:+.1f}"
    ps = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"
    names = {"danzero": "DanZero"}
    lines = []
    if head:
        lines += ["Head to head against DanZero, planned before the matches: a win rate whose 95% interval over deals lies above",
                  "50% beats it. For refined search the plan expected this and does not count it as a finding of its own.", "", "| Agent | Matches | Won | Win rate | |", "|---|---:|---:|---|---|"]
        for r in head:
            lines.append(f"| {labels[r['agent']]} | {r['matches']:,} | {r['wins']:,} | {100 * r['winRate']:.1f}% ({100 * r['ci95'][0]:.1f} to "
                         f"{100 * r['ci95'][1]:.1f}) | {'beats DanZero' if r['ci95'][0] > 0.5 else 'does not beat DanZero' if r['ci95'][1] < 0.5 else 'not decided'} |")
        lines.append("")
    if planned:
        lines += ["Comparisons fixed before their matches were played, paired by deal: points of win rate with a 95% interval",
                  "over deals. A gain counts only if its interval is above 0.", "",
                  "| Agent | Compared with | Opponents | Matches each | Win rates | Difference, points | Elo | p |",
                  "|---|---|---|---:|---|---|---:|---:|"]
        for r in planned:
            lines.append(f"| {labels[r['agent']]} | {labels[r['against']]} | {', '.join(names.get(o, o) for o in r['opponents'])} | {2 * r['deals']:,} | "
                         f"{100 * r['rates'][0]:.1f}% and {100 * r['rates'][1]:.1f}% | {pts(r['points'])} ({pts(r['ci95'][0])} to {pts(r['ci95'][1])}) | "
                         f"{r['elo']:+.0f} | {ps(r['p'])} |")
        lines.append("")
    if refined:
        lines += ["The three main outcomes of benchmark/refined-preregistration.md, against DanZero, with Holm's adjusted p-value",
                  "over the three. Points of win rate with a 95% interval over deals.", "",
                  "| Agent | Compared with | Matches each | Difference, points | Elo | Adjusted p | |", "|---|---|---:|---|---:|---:|---|"]
        for r in refined:
            lines.append(f"| {labels[r['agent']]} | {labels[r['against']] if r['against'] else 'winning half its matches'} | {2 * r['deals']:,} | "
                         f"{pts(r['points'])} ({pts(r['ci95'][0])} to {pts(r['ci95'][1])}) | {r['elo']:+.0f} | {ps(r['holm'])} | "
                         f"{'better' if r['holm'] < 0.05 and r['points'] > 0 else 'worse' if r['holm'] < 0.05 else 'not shown'} |")
        lines.append("")
    lines += [f"{len(rows)} other comparisons on the step 6 deals, paired by deal, most of them chosen after earlier results were",
             "seen. Points of win rate with a 95% interval over deals; Holm's adjusted p-value over this table. Clear means",
             "an adjusted p below 0.05. Win rates are on the deals both agents finished.", "",
             "| Agent | Compared with | Opponents | Win rates | Difference, points | Elo | p | Adjusted p | |",
             "|---|---|---|---|---|---:|---:|---:|---|"]
    for r in rows:
        lines.append(f"| {labels[r['agent']]} | {labels[r['against']]} | {', '.join(names.get(o, o) for o in r['opponents'])} | "
                     f"{100 * r['rates'][0]:.1f}% and {100 * r['rates'][1]:.1f}% | {pts(r['points'])} ({pts(r['ci95'][0])} to {pts(r['ci95'][1])}) | "
                     f"{r['elo']:+.0f} | {ps(r['p'])} | {ps(r['holm'])} | {'clear' if r['clear'] else 'not clear'} |")
    lines += ["", "Training recipes on ai2, ai3 and ai7 pooled. The interval over runs treats every training run as one draw",
              "from its recipe and assumes both recipes spread equally from run to run. With one new run that cannot be",
              "checked, and if the new recipe spreads 1.5 times as much, the interval covers the truth 91% of the time, not 95%.", "",
              "| Recipe | Runs, win rate | Compared runs | Each new run minus their mean, over deals | Mean difference, over runs |",
              "|---|---|---|---|---|"]
    for e in recipes:
        o = e.get("overRuns")
        lines.append(f"| {e['label']} | {', '.join(f'{100 * v:.1f}%' for v in e['new'].values())} | {', '.join(f'{100 * v:.1f}%' for v in e['old'].values())} | "
                     + "; ".join(f"{pts(d['points'])} ({pts(d['ci95'][0])} to {pts(d['ci95'][1])})" for d in e["overDeals"].values())
                     + f" | {f'{pts(o[0])} ({pts(o[1])} to {pts(o[2])})' if o else 'one run each: not known'} |")
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# Every run of the 10-times recipe, by its final network.
LONG_RUNS = ["long", "long76", "long82"]

if __name__ == "__main__":
    main()
