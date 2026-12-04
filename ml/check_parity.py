"""Checks that the agent computes the same Q-values in Node (agents/neural.mjs) as in
PyTorch, for real game positions. Run from the repository root:

    python ml/check_parity.py
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from dmc import QNet, export_json  # noqa: E402

NODE = r"""
import { readFileSync } from "node:fs";
import { Game, chooseAI } from "./game/dist/engine.js";
import { seeded } from "./game/ai/arena.mjs";
import { loadNet, qValues, candidates } from "./agents/neural.mjs";
import { encodeState, encodeAction } from "./agents/features.mjs";
const net = loadNet(JSON.parse(readFileSync(process.argv[1], "utf8")));
const out = [];
for (let seed = 1; seed <= 3; seed++) {
  const g = new Game({ random: seeded(seed), manualTribute: true });
  g.levels = [2 + seed * 3, 2 + seed * 3];
  g.deal();
  while (g.phase === "playing") {
    const p = g.turn, c = candidates(g, p);
    if (c.length > 1 && out.length < 60) {
      const s = encodeState(g, p), a = c.map((m) => encodeAction(g, p, m));
      out.push({ s: [...s], a: a.map((x) => [...x]), q: qValues(net, s, a) });
    }
    const m = chooseAI(g, p, "hard", seeded(seed));
    if (m) g.play(p, m.cards.map((x) => x.id), m.key); else g.pass(p);
  }
}
console.log(JSON.stringify(out));
"""


def main() -> None:
    torch.manual_seed(0)
    model = QNet()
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


if __name__ == "__main__":
    main()
