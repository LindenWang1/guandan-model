"""Shared pieces of the self-play trainer: the network, its JSON export and the
sample format written by agents/selfplay.mjs."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Must match agents/features.mjs (checked when the JSON is loaded in Node).
STATE_DIM = 376
ACTION_DIM = 141
SAMPLE = np.dtype(
    [("s", "u1", (STATE_DIM,)), ("a", "u1", (ACTION_DIM,)), ("r", "<f4")]
)


class QNet(nn.Module):
    """Q(state, action): the predicted hand result (levels / 3) for the team."""

    def __init__(self, hidden=(256, 128, 64)):
        super().__init__()
        dims = [STATE_DIM + ACTION_DIM, *hidden]
        layers: list[nn.Module] = []
        for a, b in zip(dims, dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers.append(nn.Linear(dims[-1], 1))
        self.body = nn.Sequential(*layers)

    def forward(self, s, a):
        return self.body(torch.cat([s, a], dim=1)).squeeze(1)


def _b64(t: torch.Tensor) -> str:
    return base64.b64encode(
        t.detach().cpu().float().contiguous().numpy().astype("<f4").tobytes()
    ).decode()


def export_json(model: QNet, path: Path, meta: dict | None = None) -> None:
    linears = [m for m in model.body if isinstance(m, nn.Linear)]
    data = {
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "meta": meta or {},
        "layers": [
            {"in": m.in_features, "out": m.out_features, "w": _b64(m.weight), "b": _b64(m.bias)}
            for m in linears
        ],
    }
    Path(path).write_text(json.dumps(data))


def import_json(path: Path) -> QNet:
    data = json.loads(Path(path).read_text())
    hidden = tuple(layer["out"] for layer in data["layers"][:-1])
    model = QNet(hidden)
    linears = [m for m in model.body if isinstance(m, nn.Linear)]
    for m, layer in zip(linears, data["layers"]):
        w = np.frombuffer(base64.b64decode(layer["w"]), dtype="<f4").reshape(m.weight.shape)
        b = np.frombuffer(base64.b64decode(layer["b"]), dtype="<f4")
        m.weight.data = torch.from_numpy(w.copy())
        m.bias.data = torch.from_numpy(b.copy())
    return model


def load_samples(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=SAMPLE)
