"""Independent recheck of the step 6 table from the raw match files.

Written separately from ml/step6_table.py: counts wins from each match's team
result, recomputes Wilson intervals by solving the score-test quadratic,
checks run.mjs's own per-pairing summary, recomputes the paired gains, and
reruns every bootstrap with a different random seed (intervals should agree
to within about 0.3 points of Monte Carlo noise).

    python ml/step6_check.py [results/benchmark/step6 [results/benchmark/step6-summary.json]]

Prints every disagreement and exits with status 1 if there is any.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "results/benchmark/step6"
summ = json.loads(
    Path(
        sys.argv[2] if len(sys.argv) > 2 else "results/benchmark/step6-summary.json"
    ).read_text()
)
Z = 1.959963984540054
bad = []


def check(name, got, want, tol=1e-9):
    if isinstance(want, (list, tuple)):
        for g, w in zip(got, want):
            check(name, g, w, tol)
        return
    if abs(got - want) > tol:
        bad.append(f"{name}: recomputed {got} vs table {want}")


def wilson_quadratic(k, n):
    # solve (p - phat)^2 = Z^2 p(1-p)/n for p
    ph = k / n
    a = 1 + Z * Z / n
    b = -(2 * ph + Z * Z / n)
    c = ph * ph
    r = math.sqrt(b * b - 4 * a * c)
    return ((-b - r) / (2 * a), (-b + r) / (2 * a))


def load(agent, bot):
    m = json.loads(Path(f"{d}/{agent}-{bot}.json").read_text())
    res = {}
    for x in m["matches"]:
        seed, side = x["seed"], x["id"][-1]
        ours = 0 if side == "A" else 1  # our team: seats 0,2 on side A, 1,3 on side B
        assert x["id"].endswith("side " + side)
        w = (
            None
            if ("error" in x or x.get("winner") is None)
            else int(x["winner"] == ours)
        )
        res[(seed, side)] = w
    s = m["summary"][0]
    fin = [w for w in res.values() if w is not None]
    if (
        s["wins"] != sum(fin)
        or s["matches"] != len(fin)
        or len(s.get("errors", [])) != len(res) - len(fin)
    ):
        bad.append(
            f"{agent}-{bot}: run.mjs summary {s['wins']}/{s['matches']} err {len(s.get('errors', []))} vs {sum(fin)}/{len(fin)} err {len(res) - len(fin)}"
        )
    if len(res) != 1000:
        bad.append(f"{agent}-{bot}: {len(res)} matches recorded, expected 1000")
    return res


rng = np.random.default_rng(777)
data = {
    a: {f"ai{i}": load(a, f"ai{i}") for i in range(1, 10)}
    for a in ("search", "network")
}
byrow = {r["bot"]: r for r in summ["bots"]}
pooled_games = {"search": [], "network": []}
pooled_gain = []
for bot in byrow:
    for a in ("search", "network"):
        res = data[a][bot]
        fin = [w for w in res.values() if w is not None]
        e = byrow[bot][a]
        check(f"{bot} {a} wins", sum(fin), e["wins"], 0)
        check(f"{bot} {a} matches", len(fin), e["matches"], 0)
        check(f"{bot} {a} rate", sum(fin) / len(fin), e["winRate"])
        check(f"{bot} {a} ci", wilson_quadratic(sum(fin), len(fin)), e["ci95"], 1e-9)
        seeds = sorted({s for s, _ in res})
        pooled_games[a].append(
            np.array(
                [
                    [
                        sum(res[(s, x)] or 0 for x in "AB"),
                        sum(res[(s, x)] is not None for x in "AB"),
                    ]
                    for s in seeds
                ],
                float,
            )
        )
    S, N = data["search"][bot], data["network"][bot]
    seeds = sorted({s for s, _ in S})
    keep = [
        s
        for s in seeds
        if all(S[(s, x)] is not None and N[(s, x)] is not None for x in "AB")
    ]
    diff = np.array(
        [S[(s, "A")] + S[(s, "B")] - N[(s, "A")] - N[(s, "B")] for s in keep], float
    )
    g = byrow[bot]["gain"]
    check(f"{bot} gain deals", len(keep), g["deals"], 0)
    check(f"{bot} gain", diff.sum() / (2 * len(keep)), g["points"])
    bs = diff[rng.integers(0, len(diff), (20000, len(diff)))].mean(1) / 2
    check(
        f"{bot} gain ci (bootstrap)",
        list(np.percentile(bs, [2.5, 97.5])),
        g["ci95"],
        0.003,
    )
    pooled_gain.append(diff)

for a in ("search", "network"):
    p = summ["pooled"][a]
    tot = sum(g.sum(0) for g in pooled_games[a])
    check(f"pooled {a} wins", tot[0], p["wins"], 0)
    check(f"pooled {a} matches", tot[1], p["matches"], 0)
    bs = sum(
        g[rng.integers(0, len(g), (20000, len(g)))].sum(1) for g in pooled_games[a]
    )
    check(
        f"pooled {a} ci (bootstrap)",
        list(np.percentile(bs[:, 0] / bs[:, 1], [2.5, 97.5])),
        p["ci95"],
        0.003,
    )
m = sum(2 * len(g) for g in pooled_gain)
check(
    "pooled gain",
    sum(g.sum() for g in pooled_gain) / m,
    summ["pooled"]["gain"]["points"],
)
bs = sum(g[rng.integers(0, len(g), (20000, len(g)))].sum(1) for g in pooled_gain) / m
check(
    "pooled gain ci (bootstrap)",
    list(np.percentile(bs, [2.5, 97.5])),
    summ["pooled"]["gain"]["ci95"],
    0.003,
)

print("problems:", len(bad))
for b in bad:
    print(" ", b)
sys.exit(1 if bad else 0)
