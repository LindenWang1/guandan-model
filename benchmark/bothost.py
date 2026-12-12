"""Host one competition bot as a seat of the benchmark.

The bots in DanZero's code base (AltmanD/guandan_mcc, rl-frame/wintest/ai1
to ai9) were written as clients of the competition's offline platform: each
subclasses ws4py's WebSocketClient, receives the platform's JSON messages in
received_message() and answers an "act" message with self.send('{"actIndex":
i}'). This host runs a bot unchanged, without a network: it installs a
stand-in for ws4py, imports the bot's client file, and feeds it the
messages that benchmark/driver.py writes to standard input, one JSON object
per line. It answers every message with one line on standard output:
{"actIndex": i} for an "act" message and {} for a notification.

The bot's own printing goes to standard error, so it cannot corrupt the
protocol. Run it from a scratch directory: some bots write log or data
files to the working directory.

    python3 -I bothost.py --dir BOTDIR --client client0.py --seed 7
"""

import argparse
import importlib.util
import json
import os
import random
import sys
import types


class WebSocketClient:
    """Stand-in for ws4py.client.threadedclient.WebSocketClient."""

    def __init__(self, url=None, *args, **kwargs):
        self.url = url
        self._sent = []

    def send(self, payload, binary=False):
        self._sent.append(payload)

    def connect(self):
        pass

    def run_forever(self):
        pass

    def close(self, *args, **kwargs):
        pass

    def opened(self):
        pass

    def closed(self, code, reason=None):
        pass


def install_ws4py_stub():
    ws4py = types.ModuleType("ws4py")
    client = types.ModuleType("ws4py.client")
    threaded = types.ModuleType("ws4py.client.threadedclient")
    threaded.WebSocketClient = WebSocketClient
    client.threadedclient = threaded
    ws4py.client = client
    sys.modules.update(
        {"ws4py": ws4py, "ws4py.client": client, "ws4py.client.threadedclient": threaded}
    )


# Fixes for imports that fail in the published code, each documented in
# benchmark/README.md. Keys are bot directory names.
def apply_import_fixes(bot):
    if bot == "ai5":
        # ai5 imports `utils.utils`, but the repository has ai5/utils.py
        # (a package layout was flattened). Map the one onto the other.
        import utils  # noqa: the bot's own utils.py, first on sys.path

        sys.modules["utils.utils"] = utils
    if bot == "ai7":
        # ai7 imports `tsolve` from a test.py that was never committed, and
        # never calls it. Provide a stub that fails loudly if it is called.
        stub = types.ModuleType("test")

        def tsolve(*args, **kwargs):
            raise RuntimeError("ai7 called tsolve, which was never published")

        stub.tsolve = tsolve
        sys.modules["test"] = stub


# The bots were written for the competition platform's messages (its
# offline platform's documentation, 离线平台使用说明.pdf). OpenGuanDan's differ
# in ways the bots cannot handle, so the host rewrites each message into the
# platform's form before the bot sees it. Only values change: the action list
# keeps its length and order, so the bot's answer (an index) needs no change.
# Each rewrite is described in benchmark/README.md (W1, W2, W3, W5).
RANKS = ("", "", "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")


def platform_action(action):
    """One action in the platform's form."""
    if isinstance(action, list) and len(action) == 3:
        if all(x is None for x in action):
            return None  # W3: "nothing here" is None, not [None, None, None]
        if action[0] == "FourKings":
            # W5: OpenGuanDan names the four jokers "FourKings" with rank B;
            # the platform had no such type, and the bots read them as a bomb
            # of rank "JOKER".
            return ["Bomb", "JOKER", action[2]]
    return action


def platform_message(message):
    """A copy of an OpenGuanDan message in the competition platform's form."""
    m = dict(message)
    for key in ("curRank", "selfRank", "oppoRank"):
        # W1: the opening notice gives levels as numbers (2 to 14).
        if isinstance(m.get(key), int):
            m[key] = RANKS[m[key]]
    for key in ("curAction", "greaterAction"):
        if key in m:
            m[key] = platform_action(m[key])
    if "actionList" in m:
        m["actionList"] = [platform_action(a) for a in m["actionList"]]
    if "publicInfo" in m:
        m["publicInfo"] = [
            dict(p, playArea=platform_action(p.get("playArea"))) if isinstance(p, dict) else p
            for p in m["publicInfo"]
        ]
    leading = m.get("stage") == "play" and not any(
        isinstance(a, list) and a and a[0] == "PASS" for a in m.get("actionList", [])
    )
    if m.get("type") == "act" and (leading or m.get("stage") in ("tribute", "back")):
        # W2: when a seat leads (and when it pays or returns tribute) the
        # platform sends no current or greatest action; OpenGuanDan repeats an
        # earlier play there, sometimes from the previous hand.
        m.update(curPos=-1, curAction=None, greaterPos=-1, greaterAction=None)
    return m


def load_client(bot_dir, client_file):
    sys.path.insert(0, bot_dir)
    apply_import_fixes(os.path.basename(os.path.normpath(bot_dir)))
    spec = importlib.util.spec_from_file_location("bot_client", os.path.join(bot_dir, client_file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    classes = [
        v for v in vars(module).values()
        if isinstance(v, type) and issubclass(v, WebSocketClient) and v is not WebSocketClient
    ]
    if len(classes) != 1:
        raise RuntimeError("expected one client class in {}, found {}".format(client_file, classes))
    return classes[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="the bot's directory")
    parser.add_argument("--client", required=True, help="its client file, inside --dir")
    parser.add_argument("--name", default="client0", help="name passed in the client's URL")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    sys.stdout = sys.stderr
    random.seed(args.seed)
    try:
        import numpy

        numpy.random.seed(args.seed % 2**32)
    except ImportError:
        pass
    install_ws4py_stub()
    client = load_client(os.path.abspath(args.dir), args.client)("ws://127.0.0.1:23456/game/" + args.name)

    for line in sys.stdin:
        if not line.strip():
            continue
        message = json.loads(line)
        client._sent.clear()
        client.received_message(json.dumps(platform_message(message)))
        if message.get("type") == "act":
            if len(client._sent) != 1:
                raise RuntimeError("bot sent {} replies to an act message".format(len(client._sent)))
            reply = json.loads(client._sent[0])
            protocol.write(json.dumps({"actIndex": int(reply["actIndex"])}) + "\n")
        else:
            if client._sent:
                raise RuntimeError("bot replied to a notification: {}".format(client._sent))
            protocol.write("{}\n")


if __name__ == "__main__":
    main()
