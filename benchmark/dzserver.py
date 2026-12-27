"""DanZero's network as a server for the search agent (agents/dzsearch.mjs).

Search plays many positions forward with DanZero's network at once. Node's
loops compute the network about 40 times slower than numpy, so the search
sends each batch of positions to this process, which answers with the
value of every legal action. The two talk over two named pipes, so the Node
side can wait for each answer synchronously.

    python3 -I benchmark/dzserver.py --model <q_network.ckpt> --requests <fifo> --answers <fifo>

A request is little-endian: int32 number of positions S, int32 number of
actions R, S x 513 float32 states (agents/danzero.mjs stateFeatures), S
int32 action counts, then R x 54 int8 actions (card2array of each action).
The answer is R float32 values, in request order. A request with S = 0, or
the end of the request pipe, ends the server.

The network is the one in benchmark/bothost.py (DMCNetwork): the same
weights, loaded by the same safe loader, and the same float32 sums, its
first layer split into the state part (once per position) and the action
part. Values agree with the Python client's to within float32 rounding.
"""

import argparse
import os
import struct
import sys

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"


def read_exact(f, n):
    data = bytearray()
    while len(data) < n:
        chunk = f.read(n - len(data))
        if not chunk:
            raise SystemExit("request cut short" if data else 0)
        data += chunk
    return bytes(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--answers", required=True)
    args = ap.parse_args()
    # First of all, since the Node side waits here: a failure below (no numpy,
    # a broken file) then closes the pipes, which it notices.
    req = open(args.requests, "rb", buffering=0)
    ans = open(args.answers, "wb", buffering=0)
    import numpy as np

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bothost import load_weights

    w = load_weights(args.model)
    w1, b1 = w[0], w[1]
    w1s, w1a = w1[:513], w1[513:]
    rest = list(zip(w[2::2], w[3::2]))
    while True:
        s, r = struct.unpack("<ii", read_exact(req, 8))
        if s == 0:
            break
        states = np.frombuffer(read_exact(req, 4 * 513 * s), dtype="<f4").reshape(s, 513)
        counts = np.frombuffer(read_exact(req, 4 * s), dtype="<i4")
        actions = np.frombuffer(read_exact(req, 54 * r), dtype=np.int8).reshape(r, 54).astype(np.float32)
        base = states @ w1s + b1
        h = np.tanh(np.repeat(base, counts, axis=0) + actions @ w1a)
        for i, (k, b) in enumerate(rest):
            h = h @ k + b
            if i < len(rest) - 1:
                h = np.tanh(h)
        ans.write(np.ascontiguousarray(h[:, 0], dtype="<f4").tobytes())


if __name__ == "__main__":
    main()
