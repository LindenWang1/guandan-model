"""Step 6 results table: search and the network alone against the 9 bots.

    python ml/step6_table.py [--dir results/benchmark/step6] [--out results/benchmark/step6]

Reads the per-bot results of benchmark/run.mjs (search-aiN.json and
network-aiN.json, written by benchmark/run_step6.sh) and writes
<out>.md (the table) and <out>-summary.json (every number in it).

For each bot and agent: wins out of matches played, with a 95% Wilson
interval. Pooled over the bots: the win rate with a 95% interval from a
bootstrap over deals within each bot (each bot keeps its number of deals;
every finished match counts, also one whose partner match on the deal errored).
The gain from search is paired: on each deal both agents played both sides,
so the difference is taken deal by deal, and its interval is a bootstrap over
deals (20,000 resamples, fixed seed), per bot and pooled in the same way.
A deal is left out of a paired comparison if either agent's match on it
errored. Also checks that the network's first 100 deals give exactly the
step 4 results (results/benchmark/step4.json).
"""

from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

REPS = 20_000
BOTS = [f"ai{i}" for i in range(1, 10)]
AGENTS = ("search", "network")


def wilson(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def deals(path: str) -> tuple[dict, dict]:
    """{seed: [win on side A, win on side B]} (None for an errored match), and the summary."""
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
    return out, d


def boot_pooled(groups: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Bootstrap totals of per-deal values (one column or more), resampled within each group."""
    total = np.zeros((REPS,) + groups[0].shape[1:])
    for g in groups:
        total += g[rng.integers(0, len(g), (REPS, len(g)))].sum(1)
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default="results/benchmark/step6")
    ap.add_argument("--out", default="results/benchmark/step6")
    ap.add_argument("--step4", default="results/benchmark/step4.json")
    args = ap.parse_args()

    data = {
        a: {b: deals(os.path.join(args.dir, f"{a}-{b}.json")) for b in BOTS}
        for a in AGENTS
    }
    rows, per_agent, paired = [], {a: [] for a in AGENTS}, []
    rng = np.random.default_rng(1)
    for b in BOTS:
        row: dict = {"bot": b}
        for a in AGENTS:
            dl, d = data[a][b]
            s = d["summary"][0]
            played = [w for pair in dl.values() for w in pair if w is not None]
            wins, n = int(sum(played)), len(played)
            lo, hi = wilson(wins, n)
            seats = s["ourSeats"]
            entry = {
                "agent": s["agent"],
                "deals": len(dl),
                "matches": n,
                "errors": 2 * len(dl) - n,
                "wins": wins,
                "winRate": wins / n,
                "ci95": [lo, hi],
                "meanHands": s["meanHands"],
                "unreadPlays": seats["unreadPlays"],
                "countMismatches": seats["countMismatches"],
                "notExact": sum(v for k, v in seats["match"].items() if k != "exact"),
                "seatSeconds": sum(
                    sum(
                        m["seconds"][k]
                        for k in ((0, 2) if m["id"].endswith("A") else (1, 3))
                    )
                    for m in d["matches"]
                    if m.get("seconds")
                ),
            }
            if "search" in seats:
                q = seats["search"]
                entry["search"] = {
                    "choices": q["decisions"],
                    "searched": q["searched"],
                    "searchedShare": q["searched"] / q["decisions"],
                    "stoppedEarly": q["tooLong"],
                    "switched": q["switched"],
                    "msPerSearched": q["ms"] / q["searched"] if q["searched"] else 0.0,
                    "maxMs": q["maxMs"],
                }
            row[a] = entry
            per_agent[a].append(
                np.array(
                    [
                        (
                            sum(w for w in p if w is not None),
                            sum(w is not None for w in p),
                        )
                        for p in dl.values()
                    ],
                    float,
                )
            )
        # Paired gain: deals both agents played without error, both sides.
        ds, dn = data["search"][b][0], data["network"][b][0]
        common = sorted(
            s for s in ds if s in dn and None not in ds[s] and None not in dn[s]
        )
        diff = np.array([sum(ds[s]) - sum(dn[s]) for s in common], float)
        n = 2 * len(common)
        boots = diff[rng.integers(0, len(diff), (REPS, len(diff)))].sum(1) / n
        lo, hi = np.percentile(boots, [2.5, 97.5])
        row["gain"] = {"deals": len(common), "points": diff.sum() / n, "ci95": [lo, hi]}
        paired.append(diff)
        rows.append(row)

    pooled = {}
    for a in AGENTS:
        wins = sum(r[a]["wins"] for r in rows)
        n = sum(r[a]["matches"] for r in rows)
        # Ratio of totals: a deal with one errored match still counts its other match.
        groups = per_agent[a]
        boots = boot_pooled(groups, rng)
        lo, hi = np.percentile(boots[:, 0] / boots[:, 1], [2.5, 97.5])
        pooled[a] = {"wins": wins, "matches": n, "winRate": wins / n, "ci95": [lo, hi]}
    m = sum(2 * len(g) for g in paired)
    boots = boot_pooled(paired, rng) / m
    lo, hi = np.percentile(boots, [2.5, 97.5])
    pooled["gain"] = {"points": sum(g.sum() for g in paired) / m, "ci95": [lo, hi]}

    # The network's first 100 deals against step 4's recorded matches.
    with open(args.step4) as f:
        step4 = json.load(f)
    old = {
        m["id"]: (m.get("winner"), [h["order"] for h in m.get("hands", [])])
        for m in step4["matches"]
    }
    same = differ = 0
    for b in BOTS:
        for mt in data["network"][b][1]["matches"]:
            if mt["id"] in old:
                now = (mt.get("winner"), [h["order"] for h in mt.get("hands", [])])
                same += now == old[mt["id"]]
                differ += now != old[mt["id"]]
    repro = {"step4Matches": same + differ, "identical": same, "different": differ}

    summary = {"bots": rows, "pooled": pooled, "step4Reproduced": repro}
    with open(args.out + "-summary.json", "w") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")

    pct = lambda x: f"{100 * x:.1f}%"
    ci = lambda c: f"{100 * c[0]:.1f} to {100 * c[1]:.1f}"
    pts = lambda x: f"{100 * x:+.1f}"
    lines = [
        "| Bot | Search wins | 95% interval | Network alone wins | 95% interval | Gain from search, points | 95% interval |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        s, w, g = r["search"], r["network"], r["gain"]
        lines.append(
            f"| {r['bot']} | {s['wins']}/{s['matches']} = {pct(s['winRate'])} | {ci(s['ci95'])} | "
            f"{w['wins']}/{w['matches']} = {pct(w['winRate'])} | {ci(w['ci95'])} | {pts(g['points'])} | "
            f"{pts(g['ci95'][0])} to {pts(g['ci95'][1])} |"
        )
    s, w, g = pooled["search"], pooled["network"], pooled["gain"]
    lines.append(
        f"| All 9 | {s['wins']}/{s['matches']} = {pct(s['winRate'])} | {ci(s['ci95'])} | "
        f"{w['wins']}/{w['matches']} = {pct(w['winRate'])} | {ci(w['ci95'])} | {pts(g['points'])} | "
        f"{pts(g['ci95'][0])} to {pts(g['ci95'][1])} |"
    )
    lines.append("")
    lines.append(
        f"Network's first 100 deals per bot against step 4: {repro['identical']} of "
        f"{repro['step4Matches']} matches identical."
    )
    text = "\n".join(lines) + "\n"
    with open(args.out + ".md", "w") as f:
        f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
