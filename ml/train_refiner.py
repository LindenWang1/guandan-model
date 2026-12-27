"""Trains the small network over the tuned Expert (agents/kernel/rollout.c, Net).

    python ml/train_refiner.py --train runs/refiner/r1 --val runs/refiner/v1 --out runs/refiner/net1.json

The data come from agents/harvest.mjs. Every record is one choice of a
self-play hand: numbers about the table, numbers about each alternative, and
the levels each alternative won when the hand was played out from the real
position. The network's output is added to Expert's score for the alternative,
and the sums make a softmax policy. Training raises that policy's expected
result directly: the loss is minus the sum over alternatives of probability
times levels won. A single play-out is noisy, but its noise does not depend on
the network, so the gradient is unbiased.

The figure of merit on held-out hands is the gain: levels won by the
highest-scoring alternative minus those won by the move Expert's score alone
picks, averaged over the choices.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

NCTX, NOPT, NH, NG = 86, 36, 64, 16
# What each number is divided by, so that all inputs are about 1 at most.
CTX_SCALE = [1] * 4 + [27] * 4 + [1] * 12 + [32, 10, 2, 1, 2, 2, 2, 1, 4, 4, 4, 10, 5] + [1] * 7 + [10] + [4] * 13 + [2] * 2 + [8] * 13 + [2] * 2 + [20] * 15
OPT_SCALE = [50, 1, 1, 16, 8, 1, 1, 1] + [1] * 7 + [1, 5, 1, 10, 5, 27, 1, 1, 1, 1, 1, 1, 1, 1, 1] + [1, 1, 1, 10, 2, 1]


def load(folder: Path):
    """ctx [n, NCTX], options [m, NOPT], levels won [m], option counts [n], the played pick [n]."""
    ctx, opt, q, count, pick = [], [], [], [], []
    for f in sorted(folder.glob("part*.bin")):
        raw = np.fromfile(f, dtype=np.int8)
        at, starts = 0, []
        while at < raw.size:
            starts.append(at)
            at += 3 + NCTX + int(raw[at]) * (NOPT + 1)
        starts = np.asarray(starts)
        k = raw[starts].astype(np.int64)
        ctx.append(raw[starts[:, None] + np.arange(3, 3 + NCTX)])
        first = np.repeat(starts + 3 + NCTX, k) + (NOPT + 1) * (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k))
        for i in range(0, len(first), 2_000_000):
            part = raw[first[i:i + 2_000_000, None] + np.arange(NOPT + 1)]
            opt.append(part[:, :NOPT])
            q.append(part[:, NOPT])
        count.append(k)
        pick.append(raw[starts + 1].astype(np.int64))
    return np.concatenate(ctx), np.concatenate(opt), np.concatenate(q), np.concatenate(count), np.concatenate(pick)


class Refiner(nn.Module):
    def __init__(self, skip: float):
        super().__init__()
        self.c = nn.Linear(NCTX, NH)
        self.o = nn.Linear(NOPT, NH, bias=False)
        self.g = nn.Linear(NH, NG)
        self.y = nn.Linear(NG, 1, bias=False)
        self.skip = nn.Parameter(torch.tensor(float(skip)))
        nn.init.zeros_(self.y.weight)
        self.register_buffer("cs", 1 / torch.tensor(CTX_SCALE, dtype=torch.float32))
        self.register_buffer("os", 1 / torch.tensor(OPT_SCALE, dtype=torch.float32))

    def forward(self, ctx, opt, owner):
        h = torch.relu(self.c(ctx * self.cs)[owner] + self.o(opt * self.os))
        return self.y(torch.relu(self.g(h))).squeeze(1) - self.skip * opt[:, 0]

    def flat(self) -> list[float]:
        """The numbers in the order of the C struct."""
        a = (self.c.weight * self.cs).T
        b = (self.o.weight * self.os).T
        parts = [torch.ones(1), self.skip.view(1), a, b, self.c.bias, self.g.weight.T, self.g.bias, self.y.weight]
        return [float(v) for p in parts for v in p.detach().cpu().reshape(-1)]

    def load_flat(self, v: list[float]) -> None:
        t, at = torch.tensor(v), 2
        def take(*shape):
            nonlocal at
            n = int(np.prod(shape)); out = t[at:at + n].view(*shape); at += n
            return out
        with torch.no_grad():
            self.skip.copy_(t[1])
            self.c.weight.copy_(take(NCTX, NH).T / self.cs)
            self.o.weight.copy_(take(NOPT, NH).T / self.os)
            self.c.bias.copy_(take(NH))
            self.g.weight.copy_(take(NH, NG).T)
            self.g.bias.copy_(take(NG))
            self.y.weight.copy_(take(1, NG))


def softmax_by(z, owner, n):
    """Softmax of z within each of the n choices; owner names the choice of every row."""
    top = torch.full((n,), -1e30).scatter_reduce(0, owner, z, "amax")
    e = torch.exp(z - top.detach()[owner])
    s = torch.zeros(n).index_add(0, owner, e)
    return e / s[owner]


def batches(data, order, size):
    ctx, opt, q, count, _ = data
    start = np.cumsum(count) - count
    for i in range(0, len(order), size):
        b = order[i:i + size]
        k = count[b]
        owner = np.repeat(np.arange(len(b)), k)
        rows = np.repeat(start[b] - (np.cumsum(k) - k), k) + np.arange(k.sum())
        yield (torch.from_numpy(ctx[b].astype(np.float32)), torch.from_numpy(opt[rows].astype(np.float32)),
               torch.from_numpy(q[rows].astype(np.float32)), torch.from_numpy(owner), len(b))


def evaluate(model, data) -> dict:
    """Mean gain over Expert's score alone, its standard error, and the share of choices that change."""
    model.eval()
    gains, changed = [], []
    with torch.no_grad():
        for ctx, opt, q, owner, n in batches(data, np.arange(len(data[3])), 65536):
            z = model(ctx, opt, owner)
            top = torch.full((n,), -1e30).scatter_reduce(0, owner, z, "amax")
            is_top = z == top[owner]
            c = torch.zeros(n).index_add(0, owner, is_top.float())
            new = torch.zeros(n).index_add(0, owner, q * is_top) / c
            old = torch.zeros(n).index_add(0, owner, q * (opt[:, 1] > 0))
            same = torch.zeros(n).index_add(0, owner, (is_top & (opt[:, 1] > 0)).float())
            gains.append(new - old)
            changed.append(same == 0)
    g = torch.cat(gains)
    return {"gain": float(g.mean()), "se": float(g.std() / len(g) ** 0.5), "changed": float(torch.cat(changed).float().mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train", type=Path, nargs="+", required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", type=Path, help="carry on from this network")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--skip", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    parts = [load(p) for p in args.train]
    data = tuple(np.concatenate(x) for x in zip(*parts))
    val = load(args.val)
    model = Refiner(args.skip)
    if args.start:
        model.load_flat(json.loads(args.start.read_text())["net"])
    print(json.dumps({"train": len(data[3]), "val": len(val[3]), "start": evaluate(model, val)}), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps = args.epochs * (len(data[3]) // args.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    log, t0 = [], time.time()
    for ep in range(args.epochs):
        model.train()
        for ctx, o, q, owner, n in batches(data, rng.permutation(len(data[3])), args.batch):
            p = softmax_by(model(ctx, o, owner), owner, n)
            loss = -(p * q).sum() / n
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        log.append({"epoch": ep + 1, **evaluate(model, val), "skip": float(model.skip.detach()), "minutes": (time.time() - t0) / 60})
        print(json.dumps(log[-1]), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"refiner": 1, "log": log, "net": model.flat()}) + "\n")


if __name__ == "__main__":
    main()
