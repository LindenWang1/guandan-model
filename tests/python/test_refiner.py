"""The network of ml/train_refiner.py plays in the engine as it scores in PyTorch."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "ml"))


class RefinerTest(unittest.TestCase):
    def test_engine_plays_the_highest_score(self):
        import torch

        from train_refiner import Refiner, batches, load, softmax_by

        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                ["node", "agents/harvest.mjs", "--out", tmp, "--weights", "models/deep/weights.json",
                 "--net", "models/deep/refiner.json", "--hands", "300", "--jobs", "1"],
                cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            data = load(Path(tmp))
        count, pick = data[3], data[4]
        self.assertGreater(len(count), 3000)
        net = json.loads((ROOT / "models/deep/refiner.json").read_text())["net"]
        model = Refiner(0)
        model.load_flat(net)
        # The numbers survive the way into the model and out again.
        np.testing.assert_allclose(model.flat(), net, rtol=1e-5, atol=1e-7)
        with torch.no_grad():
            ctx, opt, _, owner, n = next(batches(data, np.arange(len(count)), len(count)))
            z = model(ctx, opt, owner)
            np.testing.assert_allclose(torch.zeros(n).index_add(0, owner, softmax_by(z, owner, n)), 1, rtol=1e-4)
        z, start = z.numpy(), np.cumsum(count) - count
        # The engine keeps Expert's score whole; the record rounds it and stops
        # at 127, so a choice Expert rates that badly may rank higher in PyTorch.
        # Everywhere else the played choice is the best but for the rounding.
        z = np.where(opt[:, 0].numpy() == 127, -np.inf, z)
        short = np.array([z[s:s + k].max() - z[s + p] for s, k, p in zip(start, count, pick)])
        short = short[np.isfinite(short)]
        self.assertGreater(len(short), 0.99 * len(count))
        self.assertLess(short.max(), 2 * model.skip.item())
        self.assertGreater((short <= 0).mean(), 0.99)


if __name__ == "__main__":
    unittest.main()
