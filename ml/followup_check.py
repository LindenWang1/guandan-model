"""Independent recheck of the DanZero, second-seed and search budget tables from the raw match files.

Written separately from ml/danzero_table.py, ml/replicate_table.py and
ml/budget_table.py, in the manner of ml/step6_check.py: counts wins from
each match's team result, checks run.mjs's own per-pairing summary, solves
each Wilson interval from its quadratic, recomputes every paired difference
on the deals where both matches finished, and reruns every bootstrap with
another random seed (intervals should agree to within about 0.3 points of
Monte Carlo noise).

For the search budget it also checks that every match of the timing run
(results/benchmark/budget/timing.json) equals the same match in the full
runs, field for field apart from the time taken.

    python ml/followup_check.py [danzero|replicate|budget ...]

Prints every disagreement and exits with status 1 if there is any.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

Z = 1.959963984540054
R = "results/benchmark"
bad: list[str] = []
rng = np.random.default_rng(4242)


def check(name, got, want, tol=1e-9):
    if isinstance(want, (list, tuple)):
        for g, w in zip(got, want):
            check(name, g, w, tol)
        return
    if abs(got - want) > tol:
        bad.append(f"{name}: recomputed {got} vs table {want}")


def wilson_quadratic(k, n):
    ph = k / n
    a = 1 + Z * Z / n
    b = -(2 * ph + Z * Z / n)
    r = math.sqrt(b * b - 4 * a * ph * ph)
    return ((-b - r) / (2 * a), (-b + r) / (2 * a))


def load(path, expect_agent=None, n=1000):
    m = json.loads(Path(path).read_text())
    res = {}
    for x in m["matches"]:
        side = x["id"][-1]
        assert x["id"].endswith("side " + side) and side in "AB"
        ours = 0 if side == "A" else 1
        res[(x["seed"], side)] = (
            None
            if ("error" in x or x.get("winner") is None)
            else int(x["winner"] == ours)
        )
    s = m["summary"][0]
    if expect_agent and s["agent"] != expect_agent:
        bad.append(f"{path}: agent {s['agent']}, expected {expect_agent}")
    fin = [w for w in res.values() if w is not None]
    if (
        s["wins"] != sum(fin)
        or s["matches"] != len(fin)
        or len(s.get("errors", [])) != len(res) - len(fin)
    ):
        bad.append(f"{path}: run.mjs summary disagrees with its matches")
    if len(res) != n:
        bad.append(f"{path}: {len(res)} matches, expected {n}")
    if sorted({k for k, _ in res}) != list(range(20261213, 20261213 + n // 2)):
        bad.append(f"{path}: not the step 6 seeds")
    return res


def cell(name, res, e):
    fin = [w for w in res.values() if w is not None]
    check(f"{name} wins", sum(fin), e["wins"], 0)
    check(f"{name} matches", len(fin), e["matches"], 0)
    check(f"{name} ci", wilson_quadratic(sum(fin), len(fin)), e["ci95"])


def diff(a, b):
    seeds = sorted({s for s, _ in a})
    keep = [
        s
        for s in seeds
        if all(a[(s, x)] is not None and b.get((s, x)) is not None for x in "AB")
    ]
    return np.array(
        [a[(s, "A")] + a[(s, "B")] - b[(s, "A")] - b[(s, "B")] for s in keep], float
    )


def check_diff(name, dv, e):
    check(f"{name} deals", len(dv), e["deals"], 0)
    check(f"{name} points", dv.sum() / (2 * len(dv)), e["points"])
    bs = dv[rng.integers(0, len(dv), (20000, len(dv)))].mean(1) / 2
    check(
        f"{name} ci (bootstrap)", list(np.percentile(bs, [2.5, 97.5])), e["ci95"], 0.003
    )


def per_deal(res):
    seeds = sorted({s for s, _ in res})
    return np.array(
        [
            [
                sum(res[(s, x)] or 0 for x in "AB"),
                sum(res[(s, x)] is not None for x in "AB"),
            ]
            for s in seeds
        ],
        float,
    )


def danzero():
    summ = json.loads(Path(f"{R}/danzero-summary.json").read_text())
    rows = {r["bot"]: r for r in summ["bots"]}
    games = {"danzero": [], "search": [], "network": []}
    diffs = {"search": [], "network": []}
    for i in range(1, 10):
        b = f"ai{i}"
        dz = load(f"{R}/danzero/danzero-{b}.json", "bot:danzero")
        cell(f"danzero {b}", dz, rows[b]["danzero"])
        games["danzero"].append(per_deal(dz))
        for a in ("search", "network"):
            ours = load(f"{R}/step6/{a}-{b}.json")
            cell(f"{a} {b}", ours, rows[b][a])
            games[a].append(per_deal(ours))
            dv = diff(ours, dz)
            check_diff(f"{a} minus danzero {b}", dv, rows[b][f"{a}MinusDanzero"])
            diffs[a].append(dv)
    for a, g in games.items():
        p = summ["pooled"][a]
        tot = sum(x.sum(0) for x in g)
        check(f"pooled {a} wins", tot[0], p["wins"], 0)
        check(f"pooled {a} matches", tot[1], p["matches"], 0)
        bs = sum(x[rng.integers(0, len(x), (20000, len(x)))].sum(1) for x in g)
        check(
            f"pooled {a} ci (bootstrap)",
            list(np.percentile(bs[:, 0] / bs[:, 1], [2.5, 97.5])),
            p["ci95"],
            0.003,
        )
    for a, g in diffs.items():
        m = sum(2 * len(x) for x in g)
        e = summ["pooled"][f"{a}MinusDanzero"]
        check(f"pooled {a} minus danzero", sum(x.sum() for x in g) / m, e["points"])
        bs = sum(x[rng.integers(0, len(x), (20000, len(x)))].sum(1) for x in g) / m
        check(
            f"pooled {a} minus danzero ci",
            list(np.percentile(bs, [2.5, 97.5])),
            e["ci95"],
            0.003,
        )
    for a in ("network", "search"):
        res = load(f"{R}/danzero/{a}-danzero.json")
        e = summ["headToHead"][a]
        cell(f"{a} vs danzero", res, e)
        pd = per_deal(res)
        check(
            f"{a} vs danzero deals won both sides",
            int((pd[:, 0] == 2).sum()),
            e["dealsWonBothSides"],
            0,
        )
        check(
            f"{a} vs danzero deals lost both sides",
            int(((pd[:, 0] == 0) & (pd[:, 1] == 2)).sum()),
            e["dealsLostBothSides"],
            0,
        )


def budget():
    summ = json.loads(Path(f"{R}/budget-summary.json").read_text())
    for r in summ["rows"]:
        b, k = r["bot"], r["budget"]
        path = (
            f"{R}/step6/network-{b}.json"
            if k is None
            else f"{R}/step6/search-{b}.json"
            if k == 600
            else f"{R}/budget/search{k}-{b}.json"
        )
        res = load(path)
        if k is not None and f"budget={k}," not in r["agent"]:
            bad.append(f"{b} {k}: agent {r['agent']}")
        cell(f"{b} budget {k}", res, r)
        if k != 600:
            check_diff(
                f"{b} budget {k} minus 600",
                diff(res, load(f"{R}/step6/search-{b}.json")),
                r["minus600"],
            )
    # The timing run replays the first 20 deals of each budget against ai2;
    # every match must equal the same match in the full runs, field for field
    # apart from the time taken.
    timing = json.loads(Path(f"{R}/budget/timing.json").read_text())
    full = {}
    for k, path in (
        (600, f"{R}/step6/search-ai2.json"),
        (1200, f"{R}/budget/search1200-ai2.json"),
        (2400, f"{R}/budget/search2400-ai2.json"),
    ):
        for m in json.loads(Path(path).read_text())["matches"]:
            full[(k, m["id"])] = m
    for m in timing["matches"]:
        k = int(m["id"].split("budget=")[1].split(",")[0])
        f = full.get((k, m["id"]))
        if f is None:
            bad.append(f"timing {m['id']}: not in the full run")
            continue
        for key in set(m) | set(f):
            if key != "seconds" and m.get(key) != f.get(key):
                bad.append(f"timing {m['id']} {key}: {m.get(key)} vs {f.get(key)}")
    if len(timing["matches"]) != 120:
        bad.append(f"timing: {len(timing['matches'])} matches, expected 120")


def replicate():
    summ = json.loads(Path(f"{R}/replicate-summary.json").read_text())
    rows = {r["bot"]: r for r in summ["bots"]}
    games = {"ppo2": [], "ppo12": [], "ppo13": []}
    diffs = {"ppo12": [], "ppo13": []}
    for i in range(1, 10):
        b = f"ai{i}"
        base = load(f"{R}/step6/network-{b}.json", "neural2:models/match/ppo2.json")
        cell(f"step 4 network {b}", base, rows[b]["ppo2"])
        games["ppo2"].append(per_deal(base))
        for r in ("ppo12", "ppo13"):
            res = load(
                f"{R}/replicate/{r}-{b}.json", f"neural2:models/replicate/{r}.json"
            )
            cell(f"{r} {b}", res, rows[b][r])
            games[r].append(per_deal(res))
            dv = diff(res, base)
            check_diff(f"{r} minus step 4 {b}", dv, rows[b][f"{r}MinusPpo2"])
            diffs[r].append(dv)
    for a, g in games.items():
        p = summ["pooled"][a]
        tot = sum(x.sum(0) for x in g)
        check(f"pooled {a} wins", tot[0], p["wins"], 0)
        check(f"pooled {a} matches", tot[1], p["matches"], 0)
        bs = sum(x[rng.integers(0, len(x), (20000, len(x)))].sum(1) for x in g)
        check(
            f"pooled {a} ci (bootstrap)",
            list(np.percentile(bs[:, 0] / bs[:, 1], [2.5, 97.5])),
            p["ci95"],
            0.003,
        )
    for a, g in diffs.items():
        m = sum(2 * len(x) for x in g)
        e = summ["pooled"][f"{a}MinusPpo2"]
        check(f"pooled {a} minus step 4", sum(x.sum() for x in g) / m, e["points"])
        bs = sum(x[rng.integers(0, len(x), (20000, len(x)))].sum(1) for x in g) / m
        check(
            f"pooled {a} minus step 4 ci",
            list(np.percentile(bs, [2.5, 97.5])),
            e["ci95"],
            0.003,
        )


for part in sys.argv[1:] or ["danzero", "replicate", "budget"]:
    {"danzero": danzero, "replicate": replicate, "budget": budget}[part]()
print("problems:", len(bad))
for b in bad:
    print(" ", b)
sys.exit(1 if bad else 0)
