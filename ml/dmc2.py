"""Shared pieces of the whole-match trainer (features version 2): the network,
its JSON export and the sample format written by agents/matchplay.mjs.

Version 1 (dmc.py) is unchanged, so the published networks still load there.
"""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent


def feature_dims() -> tuple[int, int]:
    """STATE_DIM and ACTION_DIM as agents/features2.mjs defines them."""
    out = subprocess.run(
        ["node", "--input-type=module", "-e",
         "import { STATE_DIM, ACTION_DIM } from './agents/features2.mjs';"
         "console.log(JSON.stringify([STATE_DIM, ACTION_DIM]))"],
        cwd=ROOT, capture_output=True, text=True, check=True)
    s, a = json.loads(out.stdout)
    return int(s), int(a)


def sample_dtype(state_dim: int, action_dim: int) -> np.dtype:
    """One record of agents/matchplay.mjs (SAMPLE_BYTES bytes, packed)."""
    return np.dtype([
        ("s", "u1", (state_dim,)),
        ("a", "u1", (action_dim,)),
        ("kind", "u1"),
        ("hand", "<f4"),
        ("match", "<f4"),
        ("after", "<u2"),
    ])


def load_samples(path: Path, dtype: np.dtype) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size % dtype.itemsize:
        raise ValueError(f"{path}: {raw.size} bytes is not a whole number of records")
    return raw.view(dtype)


def target(hand, match, after, match_weight: float, discount: float):
    """The value a choice is trained towards.

    hand is this hand's result for the chooser's team (levels / 3), match the
    match's result (+1, -1, 0) and after the number of hands still to come.
    The hand term teaches card play; the match term, discounted by how far
    away the end is, teaches what a hand is worth in the match (the Ace stage,
    the level gap, who plays at whose level). match_weight 0 gives the
    version 1 target.
    """
    return hand + match_weight * (discount ** after) * match


class QNet2(nn.Module):
    """Q(state, action) for features version 2."""

    def __init__(self, state_dim: int, action_dim: int, hidden=(512, 256, 128)):
        super().__init__()
        self.state_dim, self.action_dim = state_dim, action_dim
        dims = [state_dim + action_dim, *hidden]
        layers: list[nn.Module] = []
        for a, b in zip(dims, dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers.append(nn.Linear(dims[-1], 1))
        self.body = nn.Sequential(*layers)

    def forward(self, s, a):
        return self.body(torch.cat([s, a], dim=1)).squeeze(1)


def _b64(t: torch.Tensor) -> str:
    return base64.b64encode(
        t.detach().cpu().float().contiguous().numpy().astype("<f4").tobytes()).decode()


def export_json(model: QNet2, path: Path, meta: dict | None = None,
                extra: dict | None = None) -> None:
    """Writes the network as JSON; extra adds fields (such as the PPO stage's
    "proposal" network and "top_k", see agents/neural2.mjs)."""
    linears = [m for m in model.body if isinstance(m, nn.Linear)]
    data = {
        "features": 2,
        "state_dim": model.state_dim,
        "action_dim": model.action_dim,
        "meta": meta or {},
        "layers": [
            {"in": m.in_features, "out": m.out_features, "w": _b64(m.weight), "b": _b64(m.bias)}
            for m in linears
        ],
        **(extra or {}),
    }
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def import_json(path: Path) -> QNet2:
    data = json.loads(Path(path).read_text())
    if data.get("features") != 2:
        raise ValueError(f"{path} is not a version 2 network")
    hidden = tuple(layer["out"] for layer in data["layers"][:-1])
    model = QNet2(data["state_dim"], data["action_dim"], hidden)
    linears = [m for m in model.body if isinstance(m, nn.Linear)]
    for m, layer in zip(linears, data["layers"]):
        w = np.frombuffer(base64.b64decode(layer["w"]), dtype="<f4").reshape(m.weight.shape)
        b = np.frombuffer(base64.b64decode(layer["b"]), dtype="<f4")
        m.weight.data = torch.from_numpy(w.copy())
        m.bias.data = torch.from_numpy(b.copy())
    return model


def from_version1(path: Path, state_dim: int, action_dim: int) -> QNet2:
    """A version 2 network that scores every play exactly as the version 1
    network at path does (for example models/selfplay-phase6.json).

    The version 1 state is the first part of the version 2 state and the
    version 1 action the first part of the version 2 action (agents/
    features2.mjs), so the first layer keeps version 1's weights on those
    inputs and gets zero weights on the new ones; the other layers are copied.
    Training then starts from the published agent's card play and only has to
    learn the match: the tribute, the return and what a hand is worth.
    """
    data = json.loads(Path(path).read_text())
    if data.get("features", 1) != 1:
        raise ValueError(f"{path} is not a version 1 network")
    s1, a1 = data["state_dim"], data["action_dim"]
    if s1 > state_dim or a1 > action_dim:
        raise ValueError("the version 1 network is larger than version 2")
    hidden = tuple(layer["out"] for layer in data["layers"][:-1])
    model = QNet2(state_dim, action_dim, hidden)
    linears = [m for m in model.body if isinstance(m, nn.Linear)]
    for i, (m, layer) in enumerate(zip(linears, data["layers"])):
        w = np.frombuffer(base64.b64decode(layer["w"]), dtype="<f4").reshape(layer["out"], layer["in"])
        b = np.frombuffer(base64.b64decode(layer["b"]), dtype="<f4")
        if i == 0:
            if layer["in"] != s1 + a1:
                raise ValueError(f"{path}: first layer takes {layer['in']} inputs, not {s1 + a1}")
            full = np.zeros((layer["out"], state_dim + action_dim), np.float32)
            full[:, :s1] = w[:, :s1]
            full[:, state_dim:state_dim + a1] = w[:, s1:]
            w = full
        if w.shape != tuple(m.weight.shape):
            raise ValueError(f"{path}: layer {i} has shape {w.shape}, expected {tuple(m.weight.shape)}")
        m.weight.data = torch.from_numpy(w.copy())
        m.bias.data = torch.from_numpy(b.copy())
    return model
