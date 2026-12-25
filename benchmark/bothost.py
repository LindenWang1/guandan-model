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
import inspect
import io
import json
import os
import pickle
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


# DanZero's network. Its evaluation client (DanZero+ code, wintest/danzero)
# sends each state over ZeroMQ, serialised with pyarrow, to a TensorFlow
# process that loads the weights from q_network.ckpt and answers with the
# index of the highest-valued action. This host keeps the client unchanged
# and replaces that process with the same network in numpy, so neither
# TensorFlow, ZeroMQ nor pyarrow is needed. The network (wintest/danzero/
# model.py) is a multilayer perceptron, 567 inputs, five tanh layers of 512
# and one linear output, the weights saved in TensorFlow's order: kernel
# (inputs x outputs), then bias, layer by layer.
class SafeWeights(pickle.Unpickler):
    """Reads a pickled list of numpy arrays and refuses anything else, so a
    downloaded weights file cannot run code when it is loaded."""

    ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError("refused {}.{} in a weights file".format(module, name))
        import numpy

        if name == "_reconstruct":
            return numpy._core.multiarray._reconstruct
        return getattr(numpy, name)


def load_weights(path):
    import numpy

    with open(path, "rb") as f:
        weights = SafeWeights(io.BytesIO(f.read())).load()
    shapes = [w.shape for w in weights]
    expected = [(567, 512), (512,)] + [(512, 512), (512,)] * 4 + [(512, 1), (1,)]
    if shapes != expected or any(w.dtype != numpy.float32 for w in weights):
        raise ValueError("unexpected weights in {}: {}".format(path, shapes))
    return weights


class DMCNetwork:
    """DanZero's value network: the score of each legal action, one row each."""

    def __init__(self, weights):
        self.layers = list(zip(weights[0::2], weights[1::2]))

    def values(self, x):
        import numpy

        h = numpy.asarray(x, dtype=numpy.float32)
        for i, (kernel, bias) in enumerate(self.layers):
            h = h @ kernel + bias
            if i < len(self.layers) - 1:
                h = numpy.tanh(h)
        return h

    def choose(self, state):
        # As the published player (wintest/danzero/actor.py): the first
        # action with the largest value.
        import numpy

        values = self.values(state["x_batch"])
        choice = int(numpy.argmax(values))
        if TRACE is not None:
            TRACE.write(json.dumps({
                "decision": {
                    "x": state["x_no_action"].tolist(),
                    "actions": state["legal_actions"],
                    "values": values[:, 0].tolist(),
                    "choice": choice,
                }
            }) + "\n")
        return choice


# With BOTHOST_TRACE set to a directory, the DanZero host writes every
# message it receives and every decision of the network (the state without
# the action, each legal action's cards and value, and the choice) to
# <dir>/danzero-<name>-<seed>-<n>.jsonl, for benchmark/dzparity.mjs. The name
# and seed repeat between pairings, so <n> counts up to the first free file and
# no trace overwrites another. Off by default.
TRACE = None


def install_network_stubs(network):
    """Stand-ins for zmq and pyarrow that answer the client's request with
    the network's choice, in the same process."""

    class Socket:
        def __init__(self):
            self.answer = None

        def connect(self, address):
            pass

        def send(self, state):
            self.answer = network.choose(state)

        def recv(self):
            answer, self.answer = self.answer, None
            if answer is None:
                raise RuntimeError("the client asked for an answer it never requested")
            return answer

    class Context:
        linger = 0

        def socket(self, kind):
            return Socket()

    zmq = types.ModuleType("zmq")
    zmq.Context = Context
    zmq.REQ, zmq.REP = 3, 4

    class Buffer:
        def __init__(self, value):
            self.value = value

        def to_buffer(self):
            return self.value

    pyarrow = types.ModuleType("pyarrow")
    pyarrow.serialize = Buffer
    pyarrow.deserialize = lambda value: value
    sys.modules.update({"zmq": zmq, "pyarrow": pyarrow})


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
    parser.add_argument("--model", help="DanZero's weights file, for its network's client")
    args = parser.parse_args()
    if args.model:
        # One thread for the network's matrix products: the benchmark runs
        # several seats at once, and one thread gives the same sums on any
        # machine. Set before numpy is first imported.
        for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = "1"

    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    sys.stdout = sys.stderr
    random.seed(args.seed)
    try:
        import numpy

        numpy.random.seed(args.seed % 2**32)
    except ImportError:
        pass
    install_ws4py_stub()
    if args.model:
        install_network_stubs(DMCNetwork(load_weights(args.model)))
        trace_dir = os.environ.get("BOTHOST_TRACE")
        if trace_dir:
            global TRACE
            n = 0
            while TRACE is None:
                try:
                    TRACE = open(os.path.join(trace_dir, "danzero-{}-{}-{}.jsonl".format(args.name, args.seed, n)), "x")
                except FileExistsError:
                    n += 1
    cls = load_client(os.path.abspath(args.dir), args.client)
    url = "ws://127.0.0.1:23456/game/" + args.name
    if len(inspect.signature(cls.__init__).parameters) == 3:
        # DanZero's client also takes its command-line arguments (the
        # address of its network process, which the stubs above replace).
        client = cls(url, argparse.Namespace(ip="127.0.0.1", action_port=6000))
    else:
        client = cls(url)

    for line in sys.stdin:
        if not line.strip():
            continue
        message = json.loads(line)
        if TRACE is not None:
            TRACE.write(json.dumps({"message": message}) + "\n")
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
