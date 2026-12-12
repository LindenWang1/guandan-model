"""Record OpenGuanDan's behaviour for tests/benchmark.test.mjs to compare
with our engine and our `openguandan` ruleset.

Plays whole matches in OpenGuanDan's simulator (its own table and Java move
generator, unchanged) with every seat choosing uniformly at random from
Python's random module, seeded. Writes two gzipped JSON files:

  states: every k-th "act" message of the play stage and every tribute and
    return decision: the stage, the level, the hand, the action to beat and
    OpenGuanDan's full action list.
  log: every event of the first --log-matches matches, hand by hand: the
    four dealt hands, the levels and Ace counters, each tribute, return,
    resist and play, and each hand's finishing order.

    PYTHONHASHSEED=0 python3 -I capture.py --ogd DIR --states OUT.json.gz \\
        --log LOG.json.gz [--count 6000] [--every 5] [--seed 1] [--log-matches 12]
"""

import argparse
import gzip
import json
import os
import random
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ogd", required=True, help="OpenGuanDan's guandan-java directory")
    parser.add_argument("--states", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--count", type=int, default=6000, help="play-stage states to keep")
    parser.add_argument("--every", type=int, default=5, help="keep every k-th play decision")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--log-matches", type=int, default=12)
    args = parser.parse_args()
    sys.path.insert(0, os.path.abspath(args.ogd))
    import logging

    logging.getLogger().setLevel(logging.CRITICAL)
    from engine.table import Table
    from engine.types import Card

    random.seed(args.seed)
    states, matches, plays = [], [], 0
    while sum(s["stage"] == "play" for s in states) < args.count or len(matches) < args.log_matches:
        table = Table()
        for i in range(4):
            table.add_player("p{}".format(i), i)
        logging_on = len(matches) < args.log_matches
        hands = []

        def note(messages):
            beginning = {seat: body for seat, body in messages if body.get("stage") == "beginning"}
            if beginning:
                hands.append({
                    "deal": [beginning[i]["handCards"] for i in range(4)],
                    "rank": table.rank, "belongs": table.rank_belongs,
                    "levels": [Card.RANKS[p.rank] for p in table.players],
                    "stuck": [p.stuck_times for p in table.players],
                    "resets": table.shuffle_times, "events": [],
                })
            for seat, body in messages:
                if seat != 0 or body["type"] != "notify":
                    continue
                stage = body["stage"]
                if stage in ("tribute", "back"):
                    hands[-1]["events"].append({"e": stage + "-result", "result": body["result"]})
                elif stage == "anti-tribute":
                    hands[-1]["events"].append({"e": "resist", "pos": body["antiPos"]})
                elif stage == "episodeOver":
                    hands[-1]["order"] = body["order"]

        messages = table.start()
        if logging_on:
            note(messages)
        while table.results is None:
            if table.loop in (table.enter_tribute_stage, table.start_new_episode_back_2):
                messages = table.loop()
                if logging_on:
                    note(messages)
                continue
            seat, act = [(s, b) for s, b in messages if b["type"] == "act"][-1]
            keeping = sum(x["stage"] == "play" for x in states) < args.count if states else True
            if keeping and (act["stage"] != "play" or plays % args.every == 0):
                states.append({
                    "stage": act["stage"], "level": act["curRank"], "hand": act["handCards"],
                    "greater": act["greaterAction"], "actions": act["actionList"],
                })
            if act["stage"] == "play":
                plays += 1
            index = random.randrange(len(act["actionList"]))
            if logging_on:
                hands[-1]["events"].append({"e": act["stage"], "seat": seat, "action": act["actionList"][index]})
            messages = table.loop({"actIndex": index})
            if logging_on:
                note(messages)
        matches.append({"hands": hands, "victory": table.results, "resets": table.shuffle_times}
                       if logging_on else None)
    source = "OpenGuanDan c3e89f9, uniformly random play, seed {}".format(args.seed)
    logged = [m for m in matches if m]
    with gzip.open(args.states, "wt") as f:
        json.dump({"source": source, "every": args.every, "states": states}, f, separators=(",", ":"))
    with gzip.open(args.log, "wt") as f:
        json.dump({"source": source, "matches": logged}, f, separators=(",", ":"))
    print(json.dumps({
        "states": len(states), "play": sum(s["stage"] == "play" for s in states),
        "matches": len(matches), "logged": len(logged),
        "loggedHands": sum(len(m["hands"]) for m in logged),
        "loggedResets": sum(m["resets"] for m in logged),
    }))


if __name__ == "__main__":
    main()
