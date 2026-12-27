"""Statistics shared by the scorecard and the table of claims.

Units. A deal is one match seed, played from both sides, so an agent wins 0,
1 or 2 matches on it. Every opponent is played on the same seeds, so a deal
is also shared between opponents: where two opponents play alike (ai1 and ai4
are nearly the same program), an agent wins or loses the same deals against
both. Pooled intervals therefore resample seeds, each with its matches against
every opponent at once. Resampling each opponent on its own, as the tables of
steps 6 and 8 do, treats those repeats as new evidence; it makes no visible
difference for the hard bots or all nine, but the interval for ai1 and ai4
together came out too narrow.

What an interval covers. Resampling deals covers the luck of the cards. It
does not cover the luck of training: another run of the same recipe gives
another network. seed_interval() covers that where there are several runs.
"""

from __future__ import annotations

import json
import math
import zlib

import numpy as np
from scipy import stats as st

REPS = 20_000


def wilson(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def deals(path: str) -> dict:
    """{seed: [win on side A, win on side B]}; None for a match that errored or had no winner."""
    with open(path) as f:
        d = json.load(f)
    if len(d["summary"]) != 1:
        raise SystemExit(f"{path}: expected one pairing")
    out: dict = {}
    for m in d["matches"]:
        side = m["id"].rsplit("side ", 1)[1]
        ok = not m.get("error") and m.get("winner") is not None
        win = (m["winner"] == (0 if side == "A" else 1)) if ok else None
        out.setdefault(m["seed"], [None, None])["AB".index(side)] = win
    return out


def rng_for(name: str) -> np.random.Generator:
    """One stream per number, seeded by its name, so adding a row moves no other."""
    return np.random.default_rng(zlib.crc32(name.encode()))


def ratio_boot(rows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """rows[seed] = (points, matches). Bootstrap values of total points / total matches."""
    b = np.zeros((REPS, 2))
    for i in range(0, REPS, 1000):
        b[i:i + 1000] = rows[rng.integers(0, len(rows), (1000, len(rows)))].sum(1)
    return b[:, 0] / b[:, 1]


def p_value(est: float, boots: np.ndarray) -> float:
    """Two-sided p of an estimate from the spread of its resampled values. With no spread at all
    (the same result in every deal) it is 1 for no difference and 0 for any."""
    if boots.std() > 1e-12:
        return float(2 * st.norm.sf(abs(est) / boots.std(ddof=1)))
    return 1.0 if abs(est) < 1e-12 else 0.0


def pooled_rate(dls: list[dict], name: str) -> dict:
    """Win rate over several opponents; every finished match counts."""
    seeds = sorted(set().union(*dls))
    rows = np.array([[sum(sum(w for w in d.get(s, []) if w is not None) for d in dls),
                      sum(sum(w is not None for w in d.get(s, [])) for d in dls)] for s in seeds], float)
    boots = ratio_boot(rows, rng_for(name))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    wins, n = rows.sum(0)
    # p against a win rate of one half, two-sided, as in paired_diff.
    p = p_value(wins / n - 0.5, boots)
    return {"wins": int(wins), "matches": int(n), "winRate": wins / n, "ci95": [float(lo), float(hi)], "pEven": float(p)}


def diff_rows(a: list[dict], b: list[list[dict]]) -> np.ndarray:
    """Per seed: (a's wins minus the mean wins of the agents in b, matches, a's wins, their
    mean wins), over the opponents where every agent finished both matches. a[o] and b[j][o] are
    deals() for opponent o."""
    seeds = sorted(set().union(*a))
    rows = np.zeros((len(seeds), 4))
    for o, da in enumerate(a):
        others = [x[o] for x in b]
        for i, s in enumerate(seeds):
            if all(s in d and None not in d[s] for d in (da, *others)):
                won, theirs = sum(da[s]), np.mean([sum(d[s]) for d in others])
                rows[i] += (won - theirs, 2, won, theirs)
    return rows[rows[:, 1] > 0]


def paired_diff(a: list[dict], b: list[dict] | list[list[dict]], name: str) -> dict:
    """a minus b (or minus the mean of several agents), in points of win rate, paired by deal."""
    if isinstance(b[0], dict):
        b = [b]
    rows = diff_rows(a, b)
    boots = ratio_boot(rows[:, :2], rng_for(name))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    est = rows[:, 0].sum() / rows[:, 1].sum()
    n = rows[:, 1].sum()
    rates = [float(rows[:, 2].sum() / n), float(rows[:, 3].sum() / n)]
    # Two-sided p from the normal approximation to the same resampled estimate.
    p = p_value(est, boots)
    return {"deals": int(rows[:, 1].sum() / 2), "points": float(est), "rates": rates, "ci95": [float(lo), float(hi)],
            "se": float(boots.std(ddof=1)), "p": float(p)}


def holm(ps: list[float]) -> list[float]:
    """Holm's adjusted p-values: the chance of any false claim in the family stays below the level."""
    order = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def seed_interval(values: list[float], level: float = 0.95) -> tuple[float, float, float]:
    """Mean and t interval over training runs, one value per run."""
    v = np.asarray(values, float)
    half = st.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    return float(v.mean()), float(v.mean() - half), float(v.mean() + half)


def new_run_interval(new: list[float], old: list[float]) -> tuple[float, float, float]:
    """Mean of `new` runs minus mean of `old` runs with a t interval that treats every run as a
    draw from its recipe, with one spread for both recipes (pooled variance)."""
    a, b = np.asarray(new, float), np.asarray(old, float)
    df = len(a) + len(b) - 2
    var = (((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()) / df
    half = st.t.ppf(0.975, df) * math.sqrt(var * (1 / len(a) + 1 / len(b)))
    d = float(a.mean() - b.mean())
    return d, d - half, d + half


def elo(p: float) -> float:
    """Win rate as an Elo difference, a scale without a floor or ceiling; 0% and 100% count as 0.01% off."""
    p = min(max(p, 1e-4), 1 - 1e-4)
    return 400 * math.log10(p / (1 - p))
