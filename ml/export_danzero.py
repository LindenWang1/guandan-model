"""Export DanZero's published network to JSON for the Node port (agents/danzero.mjs).

    python3 ml/export_danzero.py [--model .cache/benchmark/Danzero_plus/wintest/danzero/q_network.ckpt]
                                 [--out .cache/benchmark/danzero-net.json]

Reads the checkpoint with benchmark/bothost.py's safe loader, which accepts
only the 12 float32 arrays of DanZero's 567-512-512-512-512-512-1 network,
and writes them as JSON: {"layers": [{"w": [[...]] (inputs x outputs),
"b": [...]}, ...]}. The weights belong to DanZero+'s repository, which has no
license file, so the output goes to the benchmark's cache directory, which
git ignores, and is never committed.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmark"))
from bothost import load_weights  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=".cache/benchmark/Danzero_plus/wintest/danzero/q_network.ckpt")
    ap.add_argument("--out", default=".cache/benchmark/danzero-net.json")
    args = ap.parse_args()
    weights = load_weights(args.model)
    layers = [{"w": w.tolist(), "b": b.tolist()} for w, b in zip(weights[0::2], weights[1::2])]
    with open(args.out, "w") as f:
        json.dump({"source": "DanZero+ wintest/danzero/q_network.ckpt", "layers": layers}, f)
    print(args.out, [len(l["b"]) for l in layers])


if __name__ == "__main__":
    main()
