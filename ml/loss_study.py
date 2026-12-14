"""Why our agents lose to ai2: hand-level and move-level comparisons with ai1.

    python ml/loss_study.py --trace network:ai1=TRACE1.jsonl --trace network:ai2=TRACE2.jsonl \\
        [--trace search:ai2=TRACE3.jsonl] [--step6 results/benchmark/step6] \\
        [--out results/benchmark/loss-study]

Traces come from benchmark/trace.mjs on benchmark/step6-network.json (the step
4 network alone against a bot) or benchmark/step6-search.json (the step 5
search), on the step 6 seeds; "--trace ai2=..." means the network. Before
using a trace, each match is checked against the step 6 result file of the
same agent and bot: same winner and the same finishing order in every hand,
or the study stops.

Two kinds of numbers:
- From the step 6 result files (every match, both agents, all 9 bots): the
  share of hands each team wins and the share in which each team's player
  goes out first.
- From the traces (move by move, our agent against ai1 or ai2): the hand win
  rate by the difference in bombs held at the start of a hand; bombs played
  by phase of the hand; what a player does when an opponent's plain play is
  on the table and it holds a bomb; chances to go out taken; and what each
  team leads.

Bombs held are counted from the cards, approximately: a rank with 4 or more
cards, a triple completed by a wild card (the heart of the level rank, one per
triple), and all four jokers. Straight flushes are not counted. A phase is set
by the fewest cards held by a player on the other team when the move is made:
early above 15, middle 7 to 15, late 6 or fewer. A "natural straight" is 5
consecutive ranks held without a wild card. Intervals are 95% from a bootstrap
over matches (2,000 resamples, fixed seed).
"""

from __future__ import annotations

import argparse
import collections
import json
import os

import numpy as np

BOMBS = ("Bomb", "StraightFlush", "FourKings")
ORDER = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]
REPS = 2_000


def bombs_held(cards: list[str], level: str) -> int:
    wild = sum(c == "H" + level for c in cards)
    ranks = collections.Counter(
        c[1:] for c in cards if c != "H" + level and c[1:] not in ("B", "R")
    )
    n = sum(v >= 4 for v in ranks.values()) + min(
        wild, sum(v == 3 for v in ranks.values())
    )
    return n + (sum(c[1:] in ("B", "R") for c in cards) == 4)


def natural_straight(cards: list[str]) -> bool:
    r = {c[1:] for c in cards}
    return any(all(ORDER[i + j] in r for j in range(5)) for i in range(len(ORDER) - 4))


def phase(n: int) -> str:
    return "early" if n > 15 else ("middle" if n >= 7 else "late")


def hands_of(events: list[dict]) -> list[list[dict]]:
    out, cur = [], []
    for e in events:
        cur.append(e)
        if "end" in e:
            out.append(cur)
            cur = []
    return out


def match_counts(r: dict) -> collections.Counter:
    """Every count the study needs, for one traced match. Keys are tuples; team is "us" or "them"."""
    c: collections.Counter = collections.Counter()
    ours = 0 if r["id"].endswith("side A") else 1
    team = lambda s: "us" if s % 2 == ours else "them"
    for hand in hands_of(r["events"]):
        plays = [e for e in hand if e.get("st") == "play" and e.get("a")]
        if not plays:
            continue
        level = plays[0]["r"]
        end = hand[-1]["end"]
        win = end[0] % 2 == ours
        c["hands"] += 1
        c["handWins"] += win
        start: dict = {}
        for e in plays:
            start.setdefault(e["s"], e["h"])
        if len(start) == 4:
            d = sum(
                bombs_held(start[s], level) * (1 if s % 2 == ours else -1)
                for s in start
            )
            d = max(-3, min(3, d))
            c[("bombDiff", d)] += 1
            c[("bombDiffWins", d)] += win
        held = {s: 27 for s in range(4)}
        for e in plays:
            s, a, t = e["s"], e["a"], team(e["s"])
            held[s] = len(e["h"])
            others = [held[x] for x in range(4) if x % 2 != s % 2 and held[x] > 0]
            ph = phase(min(others)) if others else "late"
            lead = e["gp"] == -1 or e["gp"] == s
            if a[0] in BOMBS:
                c[(t, ph, "bombs")] += 1
            if (
                not lead
                and e["gp"] % 2 != s % 2
                and e["g"][0] not in BOMBS
                and bombs_held(e["h"], level) > 0
            ):
                c[(t, ph, "facing")] += 1
                c[(t, ph, "bombed")] += a[0] in BOMBS
                c[(t, ph, "passed")] += a[0] == "PASS"
            if e.get("o"):
                c[(t, "outChance")] += 1
                c[(t, "outTaken")] += a[0] != "PASS" and len(a[2]) == len(e["h"])
            if lead and a[0] != "PASS":
                c[(t, "leads")] += 1
                c[(t, "leads5")] += len(a[2]) >= 5 and a[0] not in BOMBS
                if natural_straight(e["h"]):
                    c[(t, "leadsHoldingStraight")] += 1
                    c[(t, "ledStraight")] += a[0] == "Straight"
            if a[0] != "PASS":
                held[s] = len(e["h"]) - len(a[2])
    return c


def rate(per_match: list[collections.Counter], num, den, rng) -> dict:
    x = np.array([[m[num], m[den]] for m in per_match], float)
    if x[:, 1].sum() == 0:
        return {"num": 0, "den": 0, "rate": None, "ci95": None}
    b = x[rng.integers(0, len(x), (REPS, len(x)))].sum(1)
    ok = b[:, 1] > 0
    lo, hi = np.percentile(b[ok, 0] / b[ok, 1], [2.5, 97.5])
    return {
        "num": int(x[:, 0].sum()),
        "den": int(x[:, 1].sum()),
        "rate": float(x[:, 0].sum() / x[:, 1].sum()),
        "ci95": [float(lo), float(hi)],
    }


def mean_per_hand(per_match, key, rng) -> dict:
    return rate(per_match, key, "hands", rng)


def step6_hands(path: str) -> dict:
    with open(path) as f:
        d = json.load(f)
    c: collections.Counter = collections.Counter()
    for m in d["matches"]:
        if m.get("error"):
            continue
        ours = 0 if m["id"].endswith("side A") else 1
        for h in m["hands"]:
            c["hands"] += 1
            c["won"] += h["winner"] == ours
            partner = h["order"].index((h["order"][0] + 2) % 4) + 1
            c["doubleWin" if h["winner"] == ours else "doubleLoss"] += partner == 2
    return {
        "hands": c["hands"],
        "handWinRate": c["won"] / c["hands"],
        "doubleWins": c["doubleWin"] / c["hands"],
        "doubleLosses": c["doubleLoss"] / c["hands"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--trace",
        action="append",
        required=True,
        help="[network:|search:]BOT=path, e.g. network:ai2=trace.jsonl",
    )
    ap.add_argument("--step6", default="results/benchmark/step6")
    ap.add_argument("--out", default="results/benchmark/loss-study")
    args = ap.parse_args()
    rng = np.random.default_rng(3)

    overview = {
        a: {
            f"ai{i}": step6_hands(os.path.join(args.step6, f"{a}-ai{i}.json"))
            for i in range(1, 10)
        }
        for a in ("network", "search")
    }

    traces = {}
    for spec in args.trace:
        key, path = spec.split("=", 1)
        agent, bot = key.split(":", 1) if ":" in key else ("network", key)
        if agent not in ("network", "search"):
            raise SystemExit(f"--trace {spec}: the agent is network or search")
        with open(os.path.join(args.step6, f"{agent}-{bot}.json")) as f:
            ref = {
                m["id"]: (m.get("winner"), [h["order"] for h in m.get("hands", [])])
                for m in json.load(f)["matches"]
            }
        per_match = []
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r["id"] not in ref:
                    raise SystemExit(
                        f"{path}: {r['id']} is not a step 6 {agent} match against {bot}"
                    )
                ends = [e["end"] for e in r["events"] if "end" in e]
                if (r["winner"], ends) != ref[r["id"]]:
                    raise SystemExit(f"{path}: {r['id']} differs from step 6")
                if r.get("error"):
                    continue
                per_match.append(match_counts(r))
        t: dict = {"matches": len(per_match)}
        t["handWinRate"] = rate(per_match, "handWins", "hands", rng)
        t["byBombDifference"] = {
            d: rate(per_match, ("bombDiffWins", d), ("bombDiff", d), rng)
            for d in range(-3, 4)
        }
        for team in ("us", "them"):
            u: dict = {}
            for ph in ("early", "middle", "late"):
                u[ph] = {
                    "bombsPerHand": mean_per_hand(per_match, (team, ph, "bombs"), rng),
                    "facingPlainWithBomb": {
                        "bombed": rate(
                            per_match, (team, ph, "bombed"), (team, ph, "facing"), rng
                        ),
                        "passed": rate(
                            per_match, (team, ph, "passed"), (team, ph, "facing"), rng
                        ),
                    },
                }
            u["outTaken"] = rate(
                per_match, (team, "outTaken"), (team, "outChance"), rng
            )
            u["leads5Cards"] = rate(per_match, (team, "leads5"), (team, "leads"), rng)
            u["ledStraightWhenHolding"] = rate(
                per_match, (team, "ledStraight"), (team, "leadsHoldingStraight"), rng
            )
            t[team] = u
        traces[f"{agent} against {bot}"] = t

    summary = {"step6": overview, "traces": traces}
    with open(args.out + "-summary.json", "w") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")

    pct = lambda x: "n/a" if x is None else f"{100 * x:.0f}%"
    ci = lambda r: (
        ""
        if r["ci95"] is None
        else f"{100 * r['ci95'][0]:.0f} to {100 * r['ci95'][1]:.0f}"
    )
    L = [
        "Hands in the step 6 matches (every match). A hand is won by the team whose player goes out first; a double win",
        "is a hand where both players of a team go out first and second (3 levels).",
        "",
        "| Bot | Network: hands won | Double wins | Double losses | Search: hands won | Double wins | Double losses |",
        "|---|---|---|---|---|---|---|",
    ]
    for i in range(1, 10):
        b = f"ai{i}"
        n, s = overview["network"][b], overview["search"][b]
        p1 = lambda x: f"{100 * x:.1f}%"
        L.append(
            f"| {b} | {p1(n['handWinRate'])} | {p1(n['doubleWins'])} | {p1(n['doubleLosses'])} | "
            f"{p1(s['handWinRate'])} | {p1(s['doubleWins'])} | {p1(s['doubleLosses'])} |"
        )
    bots = list(traces)
    L += [
        "",
        "Traced matches: "
        + ", ".join(f"{traces[b]['matches']} of the {b}" for b in bots)
        + ". Rates with 95% intervals; the number after each is how many cases it counts.",
        "",
    ]
    L += [
        "| Measure | " + " | ".join(b[0].upper() + b[1:] for b in bots) + " |",
        "|---|" + "---|" * len(bots),
    ]
    row = lambda name, f: L.append(
        f"| {name} | " + " | ".join(f(traces[b]) for b in bots) + " |"
    )
    fmt = lambda r: (
        f"{pct(r['rate'])} ({ci(r)}), {r['den']}" if r["rate"] is not None else "none"
    )
    row("Hands won", lambda t: fmt(t["handWinRate"]))
    for d in range(-3, 4):
        lab = {
            -3: "at least 3 fewer bombs than",
            -2: "2 fewer bombs than",
            -1: "1 fewer bomb than",
            0: "as many bombs as",
            1: "1 more bomb than",
            2: "2 more bombs than",
            3: "at least 3 more bombs than",
        }[d]
        row(
            f"Hands won when our team starts with {lab} the bots",
            lambda t, d=d: fmt(t["byBombDifference"][d]),
        )
    for team, who in (("us", "Our team"), ("them", "Bot team")):
        for ph in ("early", "middle", "late"):
            row(
                f"{who}: bombs played per hand, {ph}",
                lambda t, team=team, ph=ph: (
                    f"{t[team][ph]['bombsPerHand']['rate']:.2f}"
                ),
            )
        for ph in ("early", "middle", "late"):
            row(
                f"{who}: facing a plain play with a bomb in hand, {ph}: bombed",
                lambda t, team=team, ph=ph: fmt(
                    t[team][ph]["facingPlainWithBomb"]["bombed"]
                ),
            )
            row(
                f"{who}: same, passed",
                lambda t, team=team, ph=ph: fmt(
                    t[team][ph]["facingPlainWithBomb"]["passed"]
                ),
            )
        row(
            f"{who}: chances to go out taken",
            lambda t, team=team: fmt(t[team]["outTaken"]),
        )
        row(
            f"{who}: leads of 5 or more cards (not bombs)",
            lambda t, team=team: fmt(t[team]["leads5Cards"]),
        )
        row(
            f"{who}: led a straight when holding a natural straight",
            lambda t, team=team: fmt(t[team]["ledStraightWhenHolding"]),
        )
    text = "\n".join(L) + "\n"
    with open(args.out + ".md", "w") as f:
        f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
