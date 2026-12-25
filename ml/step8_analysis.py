"""Scores step 8 of the analysis round as pre-registered: the step 4 PPO recipe
run 10 times as long (runs/ppo-10x), against the three step 4 networks.

Networks: the long run's final network (iteration 28,070), iteration 14,030
and iteration 2,000, and the step 4 networks ppo2 (models/match/ppo2.json),
ppo12 and ppo13 (models/replicate/). Every match is an OpenGuanDan match on
the step 6 deals (config seed 20261212, 500 deals each played from both
sides).

A deal counts in a comparison only if both of its matches finished, with a
winner, for every network in that comparison; its value is wins out of 2.
"A minus the step 4 mean" is, deal by deal, A's wins minus the mean wins of
ppo2, ppo12 and ppo13. Pooling over opponents sums their deals. Intervals are
95% bootstrap intervals over deals, 20,000 resamples within each opponent,
each comparison's stream seeded by crc32 of its name as printed. The two
comparisons named "added after the run" were not pre-registered.

    python ml/step8_analysis.py --root results/benchmark --out results/benchmark/step8-summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import zlib

import numpy as np

REPS = 20_000
HARD = ["ai2", "ai3", "ai7"]
OPPONENTS = ["danzero", *HARD]
STEP4 = ["ppo2", "ppo12", "ppo13"]


def files(root: str) -> dict:
    f = {
        "final": {o: f"step8/ppo-10x-{o}.json" for o in OPPONENTS},
        "i14030": {o: f"step8/ppo-10x-i14030-{o}.json" for o in OPPONENTS},
        "i2000": {o: f"step8/ppo-10x-i2000-{o}.json" for o in OPPONENTS},
        "ppo2": {**{o: f"step6/network-{o}.json" for o in HARD}, "danzero": "danzero/network-danzero.json"},
        "ppo12": {**{o: f"replicate/ppo12-{o}.json" for o in HARD}, "danzero": "step8/ppo12-danzero.json"},
        "ppo13": {**{o: f"replicate/ppo13-{o}.json" for o in HARD}, "danzero": "step8/ppo13-danzero.json"},
    }
    return {n: {o: os.path.join(root, p) for o, p in v.items()} for n, v in f.items()}


def deals(path: str) -> tuple[dict, dict]:
    """{seed: [win on side A, win on side B]} (None for a match with an error or no winner)."""
    with open(path) as fh:
        d = json.load(fh)
    if len(d["summary"]) != 1:
        raise SystemExit(f"{path}: expected one pairing")
    out: dict = {}
    for m in d["matches"]:
        side = m["id"].rsplit("side ", 1)[1]
        ok = not m.get("error") and m.get("winner") is not None
        win = (m["winner"] == (0 if side == "A" else 1)) if ok else None
        out.setdefault(m["seed"], [None, None])["AB".index(side)] = win
    return out, d


def common(D: dict, nets: list[str], opp: str) -> list:
    return sorted(s for s in D[nets[0]][opp] if all(s in D[n][opp] and None not in D[n][opp][s] for n in nets))


def compare(D: dict, a: str, b: list[str], opps: list[str], name: str) -> dict:
    """a minus the mean of b, in points of win rate, deal by deal, pooled over opps."""
    groups = []
    for o in opps:
        seeds = common(D, [a, *b], o)
        groups.append(np.array([sum(D[a][o][s]) - np.mean([sum(D[n][o][s]) for n in b]) for s in seeds]))
    m = 2 * sum(len(g) for g in groups)
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    boot = np.zeros(REPS)
    for g in groups:
        boot += g[rng.integers(0, len(g), (REPS, len(g)))].sum(1)
    lo, hi = np.percentile(boot / m, [2.5, 97.5])
    return {"name": name, "deals": m // 2, "points": float(sum(g.sum() for g in groups) / m),
            "ci95": [float(lo), float(hi)]}


def rate(D: dict, net: str, opps: list[str], within: list[str]) -> float:
    """net's win rate over opps, on the deals that every network in within finished."""
    wins = n = 0
    for o in opps:
        for s in common(D, within, o):
            wins += sum(D[net][o][s])
            n += 2
    return wins / n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="results/benchmark")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    F = files(args.root)
    D, counts = {}, {}
    for net, by_opp in F.items():
        D[net] = {}
        for o, p in by_opp.items():
            D[net][o], d = deals(p)
            counts[f"{net} vs {o}"] = {"matches": len(d["matches"]),
                                       "unfinished": sum(v.count(None) for v in D[net][o].values())}
    rows = []
    pr = compare(D, "final", STEP4, HARD, "primary: final minus step 4 mean, ai2+ai3+ai7")
    within = ["final", *STEP4]
    pooled = {n: rate(D, n, HARD, within) for n in within}
    gain = pr["ci95"][0] > 0 and all(pooled["final"] > pooled[n] for n in STEP4)
    worse = pr["ci95"][1] < 0 and all(pooled["final"] < pooled[n] for n in STEP4)
    verdict = "gain" if gain else "worse" if worse else "no clear difference"
    rows.append(pr)
    rows.append(compare(D, "final", ["i2000"], HARD, "final minus iteration 2000, ai2+ai3+ai7"))
    rows.append(compare(D, "i14030", ["i2000"], HARD, "iteration 14030 minus iteration 2000, ai2+ai3+ai7"))
    rows.append(compare(D, "i2000", STEP4, HARD, "iteration 2000 minus step 4 mean, ai2+ai3+ai7"))
    for net in ["final", "i14030", "i2000"]:
        for o in OPPONENTS:
            rows.append(compare(D, net, STEP4, [o], f"{net} minus step 4 mean, {o}"))
    for o in OPPONENTS:
        rows.append(compare(D, "final", ["i2000"], [o], f"final minus iteration 2000, {o}"))
    # Added after the run, not pre-registered: the run's second half on its own.
    later = [compare(D, "final", ["i14030"], HARD, "added after the run: final minus iteration 14030, ai2+ai3+ai7"),
             compare(D, "final", ["i14030"], ["danzero"], "added after the run: final minus iteration 14030, danzero")]
    rates = {n: {o: rate(D, n, [o], [n]) for o in OPPONENTS} | {"hard pooled": rate(D, n, HARD, [n])} for n in F}
    out = {"verdict": verdict, "pooled_on_primary_deals": pooled, "comparisons": rows,
           "added_after_the_run": later, "win_rates": rates, "matches": counts}
    for n, r in rates.items():
        print(f"{n:7s} " + "  ".join(f"{k} {v * 100:.1f}" for k, v in r.items()))
    print("pooled on the primary's deals: " + ", ".join(f"{n} {v * 100:.2f}" for n, v in pooled.items()))
    for r in rows + later:
        print(f"{r['name']}: {r['points'] * 100:+.1f} ({r['ci95'][0] * 100:+.1f} to {r['ci95'][1] * 100:+.1f}), {r['deals']} deals")
    print("verdict:", verdict)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)
            fh.write("\n")


if __name__ == "__main__":
    main()
