"""Averages the weights of several version 2 networks of one run into one
network, as the published Phase 4 and Phase 6 networks were built (the mean of
a run's checkpoints from some iteration on). Averaging smooths out the noise
of single checkpoints, which Phase 4 found matters at small learning rates.

    python ml/average2.py --out runs/match/average.json \\
        runs/match/checkpoints/iter_00050.json runs/match/checkpoints/iter_00060.json ...

Every network must have the same features, the same layer sizes and the same
settings (the pass rule, the proposal network and top_k of the PPO stage);
the result keeps them. meta lists the networks averaged.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

SETTINGS = ("features", "state_dim", "action_dim", "partner_pass", "proposal", "top_k")


def _arr(text: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype="<f4").astype(np.float64)


def _b64(x: np.ndarray) -> str:
    return base64.b64encode(x.astype("<f4").tobytes()).decode()


def average(paths: list[Path]) -> dict:
    if not paths:
        raise ValueError("no networks to average")
    nets = [json.loads(Path(p).read_text()) for p in paths]
    first = nets[0]
    if first.get("features") != 2:
        raise ValueError(f"{paths[0]} is not a version 2 network")
    shape = [(layer["in"], layer["out"]) for layer in first["layers"]]
    for p, net in zip(paths, nets):
        for key in SETTINGS:
            if net.get(key) != first.get(key):
                raise ValueError(f"{p}: {key} differs from {paths[0]}")
        if [(layer["in"], layer["out"]) for layer in net["layers"]] != shape:
            raise ValueError(f"{p}: layer sizes differ from {paths[0]}")
    layers = []
    for i, layer in enumerate(first["layers"]):
        w = np.mean([_arr(net["layers"][i]["w"]) for net in nets], axis=0)
        b = np.mean([_arr(net["layers"][i]["b"]) for net in nets], axis=0)
        layers.append({"in": layer["in"], "out": layer["out"], "w": _b64(w), "b": _b64(b)})
    out = {key: first[key] for key in SETTINGS if key in first}
    out["meta"] = {"average_of": [str(p) for p in paths]}
    out["layers"] = layers
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("nets", type=Path, nargs="+")
    args = ap.parse_args()
    data = average(args.nets)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(args.out)
    print(f"averaged {len(args.nets)} networks into {args.out}")


if __name__ == "__main__":
    main()
