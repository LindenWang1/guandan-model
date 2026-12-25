"""The training and averaging code against small cases worked by hand.

    python -m unittest discover -s tests/python
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
import dmc2  # noqa: E402
import train_ppo as ppo  # noqa: E402

ARGS = SimpleNamespace(gamma=0.5, lam=0.5, match_weight=1.0)


def heads(rows):
    """rows: (match index, team, ends, hand result, match result)."""
    h = np.zeros(len(rows), ppo.HEADER)
    for i, (index, team, ends, hand, match) in enumerate(rows):
        h[i]["index"], h[i]["team"], h[i]["ends"], h[i]["hand"], h[i]["match"] = index, team, ends, hand, match
    return h


class Gae(unittest.TestCase):
    def test_one_trajectory_by_hand(self):
        # Rewards 0, 1 (a hand ends), then 2 + 1 (the last hand and the match).
        h = heads([(0, 0, 0, 1, 1), (0, 0, 1, 1, 1), (0, 0, 3, 2, 1)])
        v = np.array([0.0, 1.0, 2.0], np.float32)
        d2 = 3 - 2.0
        d1 = 1 + 0.5 * 2.0 - 1.0 + 0.25 * d2
        d0 = 0 + 0.5 * 1.0 - 0.0 + 0.25 * d1
        adv, ret = ppo.gae(h, v, ARGS)
        np.testing.assert_allclose(adv, [d0, d1, d2])
        np.testing.assert_allclose(ret, adv + v)

    def test_teams_and_matches_do_not_mix(self):
        h = heads([(0, 0, 3, 1, 1), (0, 1, 3, -1, -1), (1, 0, 3, -1, -1)])
        adv, _ = ppo.gae(h, np.zeros(3, np.float32), ARGS)
        np.testing.assert_allclose(adv, [2, -2, -2])


class LogProbs(unittest.TestCase):
    def test_softmax_over_each_choice(self):
        policy = lambda s, a: a[:, 0]  # an option's score is its first number
        options = torch.tensor([[0.0], [1.0], [2.0], [5.0], [5.0]])
        chosen, entropy = ppo.log_probs(policy, torch.zeros(2, 1), options, torch.tensor([0, 3, 5]),
                                        torch.tensor([2, 0]), temperature=2.0)
        p = np.exp([0, 0.5, 1.0])
        p /= p.sum()
        np.testing.assert_allclose(chosen.numpy(), [np.log(p[2]), np.log(0.5)], rtol=1e-5)
        np.testing.assert_allclose(entropy.numpy(), [-(p * np.log(p)).sum(), np.log(2)], rtol=1e-5)


class Update(unittest.TestCase):
    """One PPO step must make a choice with a positive advantage likelier, and a negative one less."""

    def step(self, advantage):
        torch.manual_seed(0)
        policy = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            policy.weight.fill_(0.0)
        f = lambda s, a: policy(a)[:, 0]
        options, offsets, picks = torch.tensor([[1.0], [0.0]]), torch.tensor([0, 2]), torch.tensor([0])
        old, _ = ppo.log_probs(f, torch.zeros(1, 1), options, offsets, picks, 1.0)
        loss = ppo.policy_loss(old, old.detach(), torch.tensor([advantage]), clip=0.2)
        loss.backward()
        with torch.no_grad():
            policy.weight -= 0.1 * policy.weight.grad
        new, _ = ppo.log_probs(f, torch.zeros(1, 1), options, offsets, picks, 1.0)
        return (new - old).item()

    def test_direction(self):
        self.assertGreater(self.step(1.0), 0)
        self.assertLess(self.step(-1.0), 0)

    def test_clipping_stops_the_gradient(self):
        new = torch.tensor([0.5], requires_grad=True)  # a ratio of 1.65, past 1.2
        ppo.policy_loss(new, torch.tensor([0.0]), torch.tensor([1.0]), clip=0.2).backward()
        self.assertEqual(new.grad.item(), 0)


class DmcTarget(unittest.TestCase):
    def test_hand_plus_discounted_match(self):
        t = dmc2.target(np.array([1.0, -1.0]), np.array([1.0, -1.0]), np.array([0, 2]), 1.0, 0.5)
        np.testing.assert_allclose(t, [2.0, -1.25])


class Averaging(unittest.TestCase):
    def test_mean_of_two_networks(self):
        import subprocess
        base = json.loads((ROOT / "models/match/start.json").read_text())
        net = dmc2.import_json(ROOT / "models/match/start.json")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            with torch.no_grad():
                for w in net.parameters():
                    w.mul_(3.0)
            extra = {k: base[k] for k in ("partner_pass",) if k in base}
            dmc2.export_json(net, d / "b.json", {}, extra or None)
            subprocess.run([sys.executable, str(ROOT / "ml/average2.py"), "--out", str(d / "m.json"),
                            str(ROOT / "models/match/start.json"), str(d / "b.json")], check=True, capture_output=True)
            mean, one = dmc2.import_json(d / "m.json"), dmc2.import_json(ROOT / "models/match/start.json")
            for a, b in zip(mean.parameters(), one.parameters()):
                self.assertTrue(torch.allclose(a, 2 * b, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
