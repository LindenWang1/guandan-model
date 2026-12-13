"""Trains the hand-guessing model of step 5 (agents/belief.mjs).

    python ml/train_belief.py --train runs/belief/train*.bin --val runs/belief/val.bin \
        --test runs/belief/test.bin --out models/match/belief.json

The data come from agents/beliefgen.mjs: per position, what the player knows
(BELIEF_DIM bytes, value * 254) and, per card kind, how its hidden copies are
split among the other three seats (split index, 255 when none is hidden).

For each kind the model gives a probability to every possible split: three
(which seat holds the one hidden copy) or six (how two copies are shared).
The loss is the average negative log-likelihood of the true splits over the
hidden kinds. Training keeps the epoch with the lowest validation loss; the
test file is scored once, at the end.

The yardstick is a uniform guess that knows only how many cards each seat
holds, the chance a uniformly random deal gives each split. A useful model
must have a clearly lower loss.

With --score MODEL.json it only scores a saved model on --test (and the
uniform guess), to recheck a reported number.

Everything is seeded (--seed); one run of 12 epochs on 2 CPU cores takes
about 7 minutes.
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
KINDS, OUTCOMES = 54, 6
PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


def belief_dim() -> int:
    out = subprocess.run(
        ["node", "--input-type=module", "-e",
         "import { BELIEF_DIM } from './agents/belief.mjs'; console.log(BELIEF_DIM)"],
        cwd=ROOT, capture_output=True, text=True, check=True)
    return int(out.stdout)


def load(paths: list[str], dim: int) -> tuple[np.ndarray, np.ndarray]:
    parts = []
    for p in paths:
        raw = np.fromfile(p, dtype=np.uint8)
        if raw.size % (dim + KINDS):
            raise ValueError(f"{p}: not a whole number of records")
        parts.append(raw.reshape(-1, dim + KINDS))
    data = np.concatenate(parts)
    return data[:, :dim], data[:, dim:]


def hidden_counts(x: np.ndarray) -> np.ndarray:
    """Hidden copies per kind (0, 1, 2), read from the state's second block."""
    return np.rint(x[:, KINDS:2 * KINDS].astype(np.float64) / 127).astype(np.int64)


class BeliefNet(nn.Module):
    def __init__(self, dim: int, hidden: list[int]):
        super().__init__()
        layers, d = [], dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, KINDS * OUTCOMES))
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(x).view(-1, KINDS, OUTCOMES)


def masked_nll(logits, labels, hidden):
    """Mean NLL of the true splits over hidden kinds; also returns the count."""
    n_valid = torch.where(hidden == 2, 6, torch.where(hidden == 1, 3, 0))
    idx = torch.arange(OUTCOMES, device=logits.device).view(1, 1, -1)
    logits = logits.masked_fill(idx >= n_valid.unsqueeze(-1), float("-inf"))
    has = hidden > 0
    logp = torch.log_softmax(logits[has], dim=-1)
    lab = labels[has].long()
    nll = -logp.gather(1, lab.unsqueeze(1)).squeeze(1)
    return nll.mean(), nll.numel()


def uniform_nll(x: np.ndarray, labels: np.ndarray) -> float:
    """NLL of a uniform random deal that knows only each seat's card count."""
    room = np.rint(x[:, [2 * KINDS + 13 + i * 135 + 108 for i in range(3)]].astype(np.float64)
                   / 254 * 27)
    total = room.sum(1, keepdims=True)
    hid = hidden_counts(x)
    tot_nll, n = 0.0, 0
    for k in range(KINDS):
        for u in (1, 2):
            rows = hid[:, k] == u
            if not rows.any():
                continue
            r, t, lab = room[rows], total[rows, 0], labels[rows, k]
            if u == 1:
                p = r[np.arange(len(lab)), lab] / t
            else:
                a = np.array([PAIRS[j][0] for j in lab])
                b = np.array([PAIRS[j][1] for j in lab])
                ra, rb = r[np.arange(len(lab)), a], r[np.arange(len(lab)), b]
                p = np.where(a == b, ra * (ra - 1), 2 * ra * rb) / (t * (t - 1))
            tot_nll += float(-np.log(np.maximum(p, 1e-12)).sum())
            n += len(lab)
    return tot_nll / n


def evaluate(model, x, y, batch=8192):
    model.eval()
    hid = torch.from_numpy(hidden_counts(x))
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch].astype(np.float32) / 254)
            loss, m = masked_nll(model(xb), torch.from_numpy(y[i:i + batch]), hid[i:i + batch])
            tot += loss.item() * m
            n += m
    return tot / n


def calibration(model, x, y, bins=10, batch=8192):
    """Expected calibration error: every possible split's predicted chance,
    binned, against how often that split was the true one."""
    model.eval()
    hid = hidden_counts(x)
    n_bin, p_bin, hit_bin = np.zeros(bins), np.zeros(bins), np.zeros(bins)
    with torch.no_grad():
        for i in range(0, len(x), batch):
            z = model(torch.from_numpy(x[i:i + batch].astype(np.float32) / 254)).numpy()
            h, lab = hid[i:i + batch], y[i:i + batch]
            for u, n in ((1, 3), (2, 6)):
                rows, kinds = np.nonzero(h == u)
                logit = z[rows, kinds, :n]
                prob = np.exp(logit - logit.max(1, keepdims=True))
                prob /= prob.sum(1, keepdims=True)
                hit = (np.arange(n)[None, :] == lab[rows, kinds][:, None]).astype(float)
                b = np.minimum((prob * bins).astype(int), bins - 1)
                np.add.at(n_bin, b.ravel(), 1)
                np.add.at(p_bin, b.ravel(), prob.ravel())
                np.add.at(hit_bin, b.ravel(), hit.ravel())
    keep = n_bin > 0
    ece = float(np.sum(np.abs(p_bin[keep] - hit_bin[keep])) / n_bin.sum())
    table = [{"bin": f"{j / bins:.1f}-{(j + 1) / bins:.1f}", "n": int(n_bin[j]),
              "predicted": p_bin[j] / n_bin[j], "observed": hit_bin[j] / n_bin[j]}
             for j in range(bins) if n_bin[j]]
    return ece, table


def b64(t):
    return base64.b64encode(t.detach().cpu().float().contiguous().numpy().astype("<f4").tobytes()).decode()


def export(model, dim, path: Path, meta: dict):
    linears = [m for m in model.body if isinstance(m, nn.Linear)]
    data = {"belief": 1, "dim": dim, "meta": meta,
            "layers": [{"in": m.in_features, "out": m.out_features, "w": b64(m.weight), "b": b64(m.bias)}
                       for m in linears]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n")


def load_model(path: Path) -> BeliefNet:
    data = json.loads(path.read_text())
    model = BeliefNet(data["dim"], [L["out"] for L in data["layers"][:-1]])
    for m, L in zip([m for m in model.body if isinstance(m, nn.Linear)], data["layers"]):
        m.weight.data = torch.from_numpy(
            np.frombuffer(base64.b64decode(L["w"]), dtype="<f4").reshape(m.weight.shape).copy())
        m.bias.data = torch.from_numpy(np.frombuffer(base64.b64decode(L["b"]), dtype="<f4").copy())
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+")
    ap.add_argument("--val")
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--score", type=Path, help="only score this saved model on --test")
    ap.add_argument("--hidden", default="512,512")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    dim = belief_dim()
    if args.score:
        xs, ys = load([args.test], dim)
        model = load_model(args.score)
        ece, table = calibration(model, xs, ys)
        print(json.dumps({"positions": len(xs), "nll": evaluate(model, xs, ys),
                          "uniform_nll": uniform_nll(xs, ys), "calibration_error": ece,
                          "calibration": table}, indent=2))
        return
    if not (args.train and args.val and args.out):
        raise SystemExit("--train, --val and --out are needed to train")
    files = sorted(f for pat in args.train for f in glob.glob(pat))
    xt, yt = load(files, dim)
    xv, yv = load([args.val], dim)
    xs, ys = load([args.test], dim)
    hidden = [int(h) for h in args.hidden.split(",")]
    model = BeliefNet(dim, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    hid_t = hidden_counts(xt)
    log = {"train_positions": len(xt), "val_positions": len(xv), "test_positions": len(xs),
           "uniform_val": uniform_nll(xv, yv), "epochs": []}
    print(json.dumps({k: log[k] for k in log if k != "epochs"}), flush=True)
    best, best_state = float("inf"), None
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        order = rng.permutation(len(xt))
        tot, n = 0.0, 0
        for i in range(0, len(order), args.batch):
            b = order[i:i + args.batch]
            xb = torch.from_numpy(xt[b].astype(np.float32) / 254)
            loss, m = masked_nll(model(xb), torch.from_numpy(yt[b]), torch.from_numpy(hid_t[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * m
            n += m
        sched.step()
        val = evaluate(model, xv, yv)
        row = {"epoch": ep + 1, "train": tot / n, "val": val, "minutes": (time.time() - t0) / 60}
        log["epochs"].append(row)
        print(json.dumps(row), flush=True)
        if val < best:
            best, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    log["best_epoch"] = min(log["epochs"], key=lambda r: r["val"])["epoch"]
    log["val"] = best
    log["test"] = evaluate(model, xs, ys)
    log["uniform_test"] = uniform_nll(xs, ys)
    meta = {"stage": "belief", "data": [Path(f).name for f in files], "hidden": hidden,
            "epochs": args.epochs, "best_epoch": log["best_epoch"], "lr": args.lr, "batch": args.batch,
            "seed": args.seed, "val_nll": best, "test_nll": log["test"],
            "uniform_val_nll": log["uniform_val"], "uniform_test_nll": log["uniform_test"]}
    export(model, dim, args.out, meta)
    args.out.with_suffix(".log.json").write_text(json.dumps(log, indent=2) + "\n")
    print(json.dumps({k: log[k] for k in ("best_epoch", "val", "test", "uniform_val", "uniform_test")}))


if __name__ == "__main__":
    main()
