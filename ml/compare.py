"""Paired comparisons of two agents on the same deals, with 95% intervals.

    # two agents/matcheval.mjs results against the same opponent and seeds
    python ml/compare.py matches results/match/ppo1-vs-expert.json results/match/phase6-vs-expert.json

    # two agents in OpenGuanDan benchmark results (benchmark/run.mjs), bot by bot
    python ml/compare.py benchmark results/benchmark/step4.json neural2:models/match/ppo1.json \\
        results/benchmark/baseline.json neural-pass:models/selfplay-phase6.json

Each seed is a pair of matches with the same deals, one from each side, so the
difference in win rate is taken seed by seed and its interval is a bootstrap
over seeds (20,000 resamples, fixed seed). A benchmark seed is left out of a
comparison if either agent's match on it errored.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

REPS = 20_000


def interval(diff: np.ndarray, n: int) -> tuple[float, float, float]:
    """Mean difference per match, with a bootstrap 95% interval over seeds."""
    rng = np.random.default_rng(1)
    boots = diff[rng.integers(0, len(diff), (REPS, len(diff)))].sum(1) / n
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return diff.sum() / n, lo, hi


def matches(a_path: str, b_path: str) -> None:
    da, db = json.load(open(a_path)), json.load(open(b_path))
    # Expert with its planned tribute return stands beside Expert on purpose.
    if da["b"].removesuffix("-planned") != db["b"].removesuffix("-planned"):
        raise SystemExit(f"different opponents: {da['b']} and {db['b']}")
    wa = {(r["seed"], r["aTeam"]): r["result"] == "win" for r in da["rows"]}
    wb = {(r["seed"], r["aTeam"]): r["result"] == "win" for r in db["rows"]}
    seeds = sorted({s for s, t in wa if {(s, 0), (s, 1)} <= set(wa) & set(wb)})
    if not seeds:
        raise SystemExit("the two files share no matches")
    if set(wa) != set(wb):
        print(f"only the {len(seeds)} deals both files played")
    diff = np.array([sum(wa[(s, t)] - wb[(s, t)] for t in (0, 1)) for s in seeds], float)
    est, lo, hi = interval(diff, 2 * len(seeds))
    print(f"{da['a']} minus {db['a']} against {da['b']}{'' if da['b'] == db['b'] else ' and ' + db['b']}: {100 * est:+.1f} points "
          f"({100 * lo:+.1f} to {100 * hi:+.1f}), {2 * len(seeds)} matches each")


def _wins(path: str, agent: str) -> dict:
    out: dict = defaultdict(dict)
    for m in json.load(open(path))["matches"]:
        name, seed, side = (x.strip() for x in m["id"].split("|"))
        ours, opp = name.split(" vs ")
        if ours != agent:
            continue
        side = side.split()[1]
        ok = not m.get("error") and m.get("winner") is not None
        out[opp][(int(seed.split()[1]), side)] = (
            m["winner"] == (0 if side == "A" else 1) if ok else None)
    if not out:
        raise SystemExit(f"{path} has no matches of {agent}")
    return out


def benchmark(a_path: str, a_agent: str, b_path: str, b_agent: str) -> None:
    wa, wb = _wins(a_path, a_agent), _wins(b_path, b_agent)
    tot = np.zeros(3)
    for opp in sorted(set(wa) & set(wb)):
        rows = []
        for s in sorted({s for s, _ in wa[opp]}):
            pa = [wa[opp].get((s, x)) for x in "AB"]
            pb = [wb[opp].get((s, x)) for x in "AB"]
            if None not in pa and None not in pb:
                rows.append((sum(pa), sum(pb)))
        r = np.array(rows, float)
        n = 2 * len(r)
        est, lo, hi = interval(r[:, 0] - r[:, 1], n)
        tot += (r[:, 0].sum(), r[:, 1].sum(), n)
        print(f"{opp}: {100 * r[:, 0].sum() / n:.1f}% against {100 * r[:, 1].sum() / n:.1f}%, "
              f"difference {100 * est:+.1f} points ({100 * lo:+.1f} to {100 * hi:+.1f}), {n} matches")
    print(f"all: {100 * tot[0] / tot[2]:.1f}% against {100 * tot[1] / tot[2]:.1f}% "
          f"over {int(tot[2])} matches")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="kind", required=True)
    m = sub.add_parser("matches")
    m.add_argument("a")
    m.add_argument("b")
    b = sub.add_parser("benchmark")
    for x in ("a", "a_agent", "b", "b_agent"):
        b.add_argument(x)
    args = ap.parse_args()
    if args.kind == "matches":
        matches(args.a, args.b)
    else:
        benchmark(args.a, args.a_agent, args.b, args.b_agent)


if __name__ == "__main__":
    main()
