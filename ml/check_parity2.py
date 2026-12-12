"""Checks that a version 2 network scores choices the same in Node
(agents/neural2.mjs) as in PyTorch (ml/dmc2.py), on real positions from
whole matches: plays, passes, tribute and return choices. It also checks
that a version 2 network started from a version 1 network
(dmc2.from_version1) scores every play exactly as that network does. Run
from the repository root:

    python ml/check_parity2.py [--v1 models/selfplay-phase6.json]
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from dmc2 import QNet2, export_json, feature_dims, from_version1  # noqa: E402

NODE = r"""
import { readFileSync } from "node:fs";
import { chooseAI } from "./fast/dist/engine.js";
import { seeded } from "./game/ai/arena.mjs";
import { candidates, qValuesBatch as qValues } from "./agents/neural.mjs";
import { encodeState2, encodeAction2, encodeCardChoice } from "./agents/features2.mjs";
import { loadNet2 } from "./agents/neural2.mjs";
import { playMatch } from "./agents/matchplay.mjs";
const net = loadNet2(JSON.parse(readFileSync(process.argv[1], "utf8")));
const out = [];
const take = (g, p, acts) => {
  if (out.length >= 120 || acts.length < 2) return;
  const s = encodeState2(g, p);
  out.push({ s: [...s], a: acts.map((x) => [...x]), q: qValues(net, s, acts) });
};
const aiRandom = seeded(5);
const team = {
  play: (g, p) => {
    take(g, p, candidates(g, p).map((m) => encodeAction2(g, p, m)));
    return chooseAI(g, p, "hard", aiRandom);
  },
  tributeChoice: (g, p, o) => (take(g, p, o.map((c) => encodeCardChoice(g, p, c, "tribute"))), o[0]),
  returnChoice: (g, p, o) => (take(g, p, o.map((c) => encodeCardChoice(g, p, c, "return"))), o[0]),
};
for (let seed = 1; seed <= 4 && out.length < 120; seed++) playMatch(seed, [team, team], { maxHands: 6 });
console.log(JSON.stringify(out));
"""

# Plays the same positions as NODE and scores each candidate play with the
# version 1 network (version 1 features) and its version 2 copy.
NODE_V1 = r"""
import { readFileSync } from "node:fs";
import { chooseAI } from "./fast/dist/engine.js";
import { seeded } from "./game/ai/arena.mjs";
import { candidates, loadNet, qValuesBatch as qValues } from "./agents/neural.mjs";
import { encodeState, encodeAction } from "./agents/features.mjs";
import { encodeState2, encodeAction2 } from "./agents/features2.mjs";
import { loadNet2 } from "./agents/neural2.mjs";
import { playMatch } from "./agents/matchplay.mjs";
const v1 = loadNet(JSON.parse(readFileSync(process.argv[1], "utf8")));
const v2 = loadNet2(JSON.parse(readFileSync(process.argv[2], "utf8")));
let worst = 0, positions = 0, actions = 0, samePick = 0;
const best = (q) => q.reduce((b, x, i) => (x > q[b] ? i : b), 0);
const aiRandom = seeded(9);
const team = {
  play: (g, p) => {
    const c = candidates(g, p);
    if (c.length >= 2) {
      const q1 = qValues(v1, encodeState(g, p), c.map((m) => encodeAction(g, p, m)));
      const q2 = qValues(v2, encodeState2(g, p), c.map((m) => encodeAction2(g, p, m)));
      for (let i = 0; i < c.length; i++) worst = Math.max(worst, Math.abs(q1[i] - q2[i]));
      positions++;
      actions += c.length;
      if (best(q1) === best(q2)) samePick++;
    }
    return chooseAI(g, p, "hard", aiRandom);
  },
  tributeChoice: (g, p, o) => o[0],
  returnChoice: (g, p, o) => o[0],
};
for (let seed = 1; seed <= 20; seed++) playMatch(seed, [team, team], { maxHands: 80 });
console.log(JSON.stringify({ worst, positions, actions, samePick }));
"""


def check_version1(v1_path: Path, state_dim: int, action_dim: int) -> None:
    model = from_version1(v1_path, state_dim, action_dim)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "net.json"
        export_json(model, path)
        res = subprocess.run(
            ["node", "--input-type=module", "-e", NODE_V1, str(v1_path.resolve()), str(path)],
            capture_output=True, text=True, check=True, cwd=Path(__file__).parent.parent,
        )
    r = json.loads(res.stdout)
    print(f"version 1 start from {v1_path.name}: {r['positions']} positions, {r['actions']} plays, "
          f"largest |Q_v1 - Q_v2| = {r['worst']:.2e}, same best play in "
          f"{r['samePick']} of {r['positions']}")
    assert r["worst"] < 1e-4 and r["samePick"] == r["positions"], "the version 2 copy differs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", type=Path, default=Path(__file__).parent.parent / "models" / "selfplay-phase6.json")
    args = ap.parse_args()
    torch.manual_seed(0)
    state_dim, action_dim = feature_dims()
    model = QNet2(state_dim, action_dim)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "net.json"
        export_json(model, path)
        res = subprocess.run(
            ["node", "--input-type=module", "-e", NODE, str(path)],
            capture_output=True, text=True, check=True, cwd=Path(__file__).parent.parent,
        )
    rows = json.loads(res.stdout)
    worst, n = 0.0, 0
    with torch.no_grad():
        for row in rows:
            a = torch.tensor(row["a"], dtype=torch.float32)
            s = torch.tensor(row["s"], dtype=torch.float32).expand(len(a), -1)
            q = model(s, a).numpy()
            worst = max(worst, float(np.abs(q - np.array(row["q"])).max()))
            n += len(a)
    print(f"{len(rows)} positions, {n} actions, largest |Q_node - Q_torch| = {worst:.2e}")
    assert worst < 1e-4, "Node and PyTorch disagree"
    check_version1(args.v1, state_dim, action_dim)


if __name__ == "__main__":
    main()
