"""Play matches as benchmark/driver.py does, and record every choice.

Wraps the driver without changing it: each "act" message a seat receives is
written down with the choice the seat made, so a match can be studied move by
move (ml/loss_study.py). The matches themselves are exactly the driver's: the
same seeds give the same deals, choices and results.

    PYTHONHASHSEED=0 python3 -I benchmark/trace.py JOB.json TRACE.jsonl

JOB.json is a driver job (benchmark/trace.mjs writes one). TRACE.jsonl gets
one line per match: {"id", "winner", "error", "events"}. Events, in order:
  {"s": seat, "st": stage ("play", "tribute", "back"), "a": the chosen action
   [type, rank, cards] (None if the reply did not name one), "n": cards held,
   "h": the cards held, "g": the action to beat [type, rank, cards],
   "gp": the seat that played it (-1 on a lead), "r": the level,
   "k": number of legal actions, "o": whether a legal play empties the hand,
   "b": whether a bomb was legal}
  {"tribute": the table's tribute result}, {"anti": the table's anti-tribute result}
  {"end": finishing order of the hand, "r": its level}
"""

import importlib.util
import json
import logging
import os
import sys

BOMBS = ("Bomb", "StraightFlush", "FourKings")


def main():
    job_path, trace_path = sys.argv[1:3]
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "driver", os.path.join(here, "driver.py")
    )
    drv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drv)
    events = []
    plain_tell = drv.Seat.tell

    def tell(self, body):
        reply = plain_tell(self, body)
        if body["type"] == "act":
            actions = body.get("actionList", [])
            hand = body.get("handCards", [])
            try:
                act = actions[reply["actIndex"]]
            except (KeyError, IndexError, TypeError):
                act = None
            events.append(
                {
                    "s": self.index,
                    "st": body["stage"],
                    "a": act,
                    "n": len(hand),
                    "h": hand,
                    "g": body.get("greaterAction"),
                    "gp": body.get("greaterPos"),
                    "r": body.get("curRank"),
                    "k": len(actions),
                    "o": any(
                        x[0] != "PASS" and len(x[2]) == len(hand) for x in actions
                    ),
                    "b": any(x[0] in BOMBS for x in actions),
                }
            )
        elif self.index == 0:
            stage = body.get("stage")
            if stage == "episodeOver":
                events.append({"end": body["order"], "r": body.get("curRank")})
            elif stage == "tribute" and body["type"] == "notify":
                events.append({"tribute": body.get("result")})
            elif stage == "anti-tribute":
                events.append({"anti": body.get("result")})
        return reply

    drv.Seat.tell = tell
    with open(job_path) as f:
        job = json.load(f)
    sys.path.insert(0, os.path.abspath(job["ogd"]))
    logging.getLogger().setLevel(logging.CRITICAL)
    from engine.table import Table

    with open(trace_path, "w") as out:
        for match in job["matches"]:
            events.clear()
            r = drv.play_match(
                Table, match, job.get("maxHands", 500), job.get("timeout", 600)
            )
            out.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "winner": r.get("winner"),
                        "error": r.get("error"),
                        "events": list(events),
                    }
                )
                + "\n"
            )
            out.flush()


if __name__ == "__main__":
    main()
