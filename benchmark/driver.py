"""Play whole Guandan matches in OpenGuanDan's simulator.

The table is OpenGuanDan's own Python engine (engine.table.Table, with its
Java move generator), unchanged: it deals, runs tribute and return, plays
each hand, climbs levels and ends the match when a team wins at A. Each of
the four seats is a separate process that receives the competition's JSON
messages on standard input, one per line, and answers each with one line:
{"actIndex": i} for an "act" message, {} for a notification. Seats are
either benchmark/bothost.py (a competition bot) or benchmark/seat.mjs (one
of our agents).

A job file lists the matches to play. The driver writes one JSON line per
match to standard output.

    PYTHONHASHSEED=0 python3 -I driver.py JOB.json

Job format:
    {"ogd": "<path to OpenGuanDan/guandan-java>",
     "maxHands": 500, "timeout": 600,
     "matches": [{"id": "...", "seed": 1,
                  "seats": [{"cmd": [...], "copy": ["<file>", ...]}, x4]}]}

The table's deals and first leader come from Python's global random
generator, seeded with the match seed, so a match replays exactly given
the same seed and seats (the seats seed their own generators).
"""

import json
import os
import random
import select
import shutil
import subprocess
import sys
import tempfile
import time


class SeatError(Exception):
    pass


class Seat:
    def __init__(self, index, spec, timeout):
        self.index = index
        self.timeout = timeout
        self.dir = tempfile.mkdtemp(prefix="seat{}-".format(index))
        for path in spec.get("copy", []):
            shutil.copy(path, self.dir)
        self.err_path = os.path.join(self.dir, "stderr.log")
        self.err = open(self.err_path, "w")
        env = dict(os.environ, PYTHONHASHSEED="0")
        self.proc = subprocess.Popen(
            spec["cmd"], cwd=self.dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.err, text=True, bufsize=1, env=env,
        )
        self.seconds = 0.0

    def tell(self, body):
        start = time.perf_counter()
        try:
            self.proc.stdin.write(json.dumps(body) + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError:
            raise SeatError(self.failure("closed its input"))
        ready, _, _ = select.select([self.proc.stdout], [], [], self.timeout)
        if not ready:
            raise SeatError(self.failure("gave no answer within {} s".format(self.timeout)))
        line = self.proc.stdout.readline()
        self.seconds += time.perf_counter() - start
        if not line:
            raise SeatError(self.failure("exited"))
        return json.loads(line)

    def failure(self, what):
        self.err.flush()
        with open(self.err_path) as f:
            tail = f.read()[-2000:]
        return "seat {} {}: {}".format(self.index, what, tail)

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.err.close()
        self.stats = None
        with open(self.err_path) as f:
            for line in f:
                if line.startswith("SEATSTATS "):
                    self.stats = json.loads(line[len("SEATSTATS "):])
        shutil.rmtree(self.dir, ignore_errors=True)


def play_match(Table, match, max_hands, timeout):
    random.seed(match["seed"])
    table = Table()
    for i in range(4):
        table.add_player("p{}".format(i), i)
    seats = [Seat(i, spec, timeout) for i, spec in enumerate(match["seats"])]
    hands, decisions = [], [0, 0, 0, 0]
    result = {"id": match["id"], "seed": match["seed"]}
    try:
        messages = table.start()
        while True:
            pending = None
            for seat_index, body in messages:
                reply = seats[seat_index].tell(body)
                if body["type"] == "act":
                    pending = (seat_index, reply, body)
                elif body["stage"] == "episodeOver" and seat_index == 0:
                    order = body["order"]
                    partner_place = order.index((order[0] + 2) % 4) + 1
                    hands.append({
                        "order": order, "rank": body["curRank"],
                        "winner": order[0] % 2, "delta": {2: 3, 3: 2, 4: 1}[partner_place],
                    })
            if table.results is not None:
                break
            if len(hands) > max_hands:
                raise SeatError("match passed {} hands".format(max_hands))
            if table.loop in (table.enter_tribute_stage, table.start_new_episode_back_2):
                messages = table.loop()
                continue
            if pending is None:
                raise SeatError("no seat was asked to act")
            seat_index, reply, body = pending
            if not table.validate(seat_index, reply):
                raise SeatError("seat {} chose an illegal action {} at stage {} ({} actions)".format(
                    seat_index, reply, body["stage"], len(body["actionList"])))
            decisions[seat_index] += 1
            messages = table.loop(reply)
        result.update({
            "winner": 0 if table.results[0] > 0 else 1,
            "resets": table.shuffle_times, "forced": table.shuffle_times >= 50,
            "decisions": decisions,
        })
    except SeatError as e:
        result["error"] = str(e)
    except Exception as e:  # a crash in the table or an unreadable answer
        result["error"] = "{}: {}".format(type(e).__name__, e)
    finally:
        for seat in seats:
            seat.close()
    result["hands"] = hands
    result["seconds"] = [round(seat.seconds, 2) for seat in seats]
    result["seats"] = [seat.stats for seat in seats]
    return result


def main():
    with open(sys.argv[1]) as f:
        job = json.load(f)
    sys.path.insert(0, os.path.abspath(job["ogd"]))
    import logging

    logging.getLogger().setLevel(logging.CRITICAL)
    from engine.table import Table

    for match in job["matches"]:
        result = play_match(Table, match, job.get("maxHands", 500), job.get("timeout", 600))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
