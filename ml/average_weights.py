"""Average the weights of several saved networks into one ("stochastic weight
averaging", Izmailov et al., 2018).

    python ml/average_weights.py --out models/x.json runs/selfplay-v3a --from 50

Each argument is a run folder (every checkpoint in it from iteration --from on
is used) or a single checkpoint file. Every network must have the same shape.
The result is an ordinary network file that agents/neural.mjs can play.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from dmc import export_json, import_json  # noqa: E402


def checkpoints(source: Path, first: int) -> list[Path]:
    if source.is_file():
        return [source]
    found = []
    for f in sorted((source / "checkpoints").glob("iter_*.json")):
        it = int(re.search(r"iter_(\d+)", f.name).group(1))
        if it >= first:
            found.append(f)
    if not found:
        raise SystemExit(f"no checkpoints from iteration {first} in {source}")
    return found


def average(files: list[Path]) -> torch.nn.Module:
    model = import_json(files[0])
    total = {k: v.clone().double() for k, v in model.state_dict().items()}
    for f in files[1:]:
        for k, v in import_json(f).state_dict().items():
            if v.shape != total[k].shape:
                raise SystemExit(f"{f} has a different shape for {k}")
            total[k] += v.double()
    model.load_state_dict({k: (v / len(files)).float() for k, v in total.items()})
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", type=Path, help="run folders or checkpoint files")
    ap.add_argument("--from", dest="first", type=int, default=50,
                    help="first iteration used from each run folder")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    files = [f for s in args.sources for f in checkpoints(s, args.first)]
    model = average(files)
    meta = {"averaged": [str(f) for f in files]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    export_json(model, args.out, meta)
    print(json.dumps({"out": str(args.out), "networks": len(files)}))


if __name__ == "__main__":
    main()
