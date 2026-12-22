"""Record DanZero's client's tribute and return choices on random hands.

For tests/danzero.test.mjs: runs the published client's own tribute() and
back_action() (DanZero+'s code, wintest/danzero/client0.py, loaded as
benchmark/bothost.py loads it) on random hands, and writes each hand, the
offered cards and the client's choice. back_action() draws at random in some
cases; here its draws are fixed to the first or the last card ("draw":
"first" or "last"), so agents/danzero.mjs can be checked with the same fixed
draws.

    python3 -I benchmark/dzback_cases.py [--cases 500] [--seed 7] [--out benchmark/fixtures/danzero-back.json]
"""

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bothost  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cases", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dir", default=os.path.join(HERE, "..", ".cache", "benchmark", "Danzero_plus", "wintest", "danzero"))
    ap.add_argument("--out", default=os.path.join(HERE, "fixtures", "danzero-back.json"))
    args = ap.parse_args()
    bothost.install_ws4py_stub()

    class Unused:
        def choose(self, state):
            raise RuntimeError("no network decisions here")

    bothost.install_network_stubs(Unused())
    cls = bothost.load_client(os.path.abspath(args.dir), "client0.py")
    client = cls("ws://127.0.0.1:23456/game/client0", argparse.Namespace(ip="127.0.0.1", action_port=6000))
    module = cls.back_action.__globals__
    deck = [s + r for s in "HSCD" for r in "23456789TJQKA"] + ["SB", "HR"]
    rng = random.Random(args.seed)
    out = []
    for k in range(args.cases):
        draw = "first" if k % 2 == 0 else "last"
        module["randint"] = (lambda a, b: a) if draw == "first" else (lambda a, b: b)
        cards = rng.sample(deck * 2, 27)
        rank = rng.choice("23456789TJQKA")
        mypos = rng.randrange(4)
        giver = rng.choice([(mypos + 1) % 4, (mypos + 2) % 4, (mypos + 3) % 4])
        tribute_result = [[giver, mypos, rng.choice(deck)]]
        msg = {"curRank": rank, "actionList": [["back", c[1], [c]] for c in cards], "handCards": cards}
        tribute_list = [["tribute", c[1], [c]] for c in rng.sample(cards + ["H" + rank], 2)]
        out.append({
            "draw": draw,
            "msg": msg,
            "mypos": mypos,
            "tribute_result": tribute_result,
            "index": client.back_action(msg, mypos, tribute_result),
            "tributeList": tribute_list,
            "tributeIndex": client.tribute(tribute_list, rank),
        })
    with open(args.out, "w") as f:
        json.dump(out, f, separators=(",", ":"))
        f.write("\n")
    print(args.out, len(out))


if __name__ == "__main__":
    main()
