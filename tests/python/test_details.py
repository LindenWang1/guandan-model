"""Details that a review broke on purpose without any earlier test noticing."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import numpy as np
import torch
from scipy import stats as st
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
import dmc, dmc2, stats, train_ppo as ppo


class Stats(unittest.TestCase):
    def test_interval_level_and_p(self):
        rng = np.random.default_rng(3)
        a = {s: [bool(x) for x in rng.random(2) < 0.55] for s in range(500)}
        b = {s: [bool(x) for x in rng.random(2) < 0.50] for s in range(500)}
        d = stats.paired_diff([a], [b], "t")
        x = np.array([sum(a[s]) - sum(b[s]) for s in a]) / 2
        se = x.std(ddof=1) / 500 ** 0.5
        self.assertAlmostEqual((d["ci95"][1] - d["ci95"][0]) / (2 * 1.96 * se), 1, delta=0.03)
        self.assertAlmostEqual(d["p"], 2 * st.norm.sf(abs(x.mean()) / se), delta=0.1 * d["p"])

    def test_unfinished_matches_do_not_count(self):
        r = stats.pooled_rate([{1: [True, None], 2: [True, False]}], "t")
        self.assertEqual((r["wins"], r["matches"]), (2, 3))

    def test_minus_the_mean_of_several(self):
        t, f = [True, True], [False, False]
        d = stats.paired_diff([{1: t, 2: t}], [[{1: t, 2: t}], [{1: f, 2: f}]], "t")
        self.assertEqual(d["points"], 0.5)

    def test_elo(self):
        self.assertAlmostEqual(stats.elo(0.75), 190.8485, places=3)


def record(team, index, state, acts, pick, hand, match, logp=np.log(0.5)):
    h = np.zeros(1, ppo.HEADER)
    h["n"], h["pick"], h["logp"], h["team"], h["ends"] = len(acts), pick, logp, team, 3
    h["hand"], h["match"], h["index"] = hand, match, index
    return h.tobytes() + state.tobytes() + acts.tobytes()


class Files(unittest.TestCase):
    def test_read_ppo(self):
        s, a = np.arange(3, dtype=np.uint8), np.arange(8, dtype=np.uint8).reshape(4, 2)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x"
            p.write_bytes(record(0, 0, s, a, 1, 1, 1) + record(1, 0, s, a[:2], 0, -1, -1))
            h, _, o, off = ppo.read_ppo(p, 3, 2)
        self.assertEqual(off.tolist(), [0, 4, 6])
        np.testing.assert_array_equal(o, np.concatenate([a, a[:2]]))


class Loss(unittest.TestCase):
    def test_clipping_on_both_sides(self):
        for logr, adv in ((0.5, 1.0), (-0.5, -1.0)):  # moved past the clip the wanted way
            new = torch.tensor([logr], requires_grad=True)
            ppo.policy_loss(new, torch.tensor([0.0]), torch.tensor([adv]), clip=0.2).backward()
            self.assertEqual(new.grad.item(), 0)
        for logr, adv in ((0.5, -1.0), (-0.5, 1.0)):  # moved the wrong way: still corrected
            new = torch.tensor([logr], requires_grad=True)
            ppo.policy_loss(new, torch.tensor([0.0]), torch.tensor([adv]), clip=0.2).backward()
            self.assertNotEqual(new.grad.item(), 0)


class Main(unittest.TestCase):
    """One iteration of main() on made-up games: every state the same and every
    return 2, so all advantages are 0 and only the entropy bonus moves the policy."""

    def test_one_iteration(self):
        S, A = ppo.feature_dims()
        seeds, seen = [], []

        class Actor:
            returncode = 0
            def __init__(self, cmd, **_):
                seeds.append(int(cmd[cmd.index("--seed") + 1]))
                acts = np.zeros((2, A), np.uint8)
                acts[0, :40] = 255
                rows = [record(t, m, np.zeros(S, np.uint8), acts, 0, 1.0, 1.0) for m in range(4) for t in (0, 1)]
                Path(cmd[cmd.index("--out") + 1]).write_bytes(b"".join(rows) * 1)
            def communicate(self):
                return json.dumps({"matches": 4, "team0Wins": 4}) + "\n", None

        real = ppo.gae
        def gae(h, v, args):
            seen.append(h.copy())
            return real(h, v, args)

        with tempfile.TemporaryDirectory() as d:
            argv = ["x", "--run", d + "/r", "--init", str(ROOT / "models/match/dmc.json"), "--max-iters", "2",
                    "--actors", "2", "--matches", "4", "--top-k", "0", "--epochs", "60", "--lr", "1e-3",
                    "--value-lr", "1e-2", "--seed", "3"]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(ppo, "feature_dims", lambda: (S, A)), \
                 mock.patch.object(ppo.subprocess, "Popen", Actor), mock.patch.object(ppo, "gae", gae), \
                 mock.patch("sys.stdout", io.StringIO()):
                ppo.main()
            state = torch.load(d + "/r/state.pt", weights_only=True)
            acts = np.zeros((2, A), np.float32)
            acts[0, :40] = 1
            def gap(path):
                q = dmc2.import_json(path)(torch.zeros(2, S), torch.from_numpy(acts)).detach()
                return abs((q[0] - q[1]).item())
            self.assertLess(gap(Path(d) / "r/latest.json"), gap(ROOT / "models/match/dmc.json"))  # entropy up
        v = ppo.VNet(S)
        v.load_state_dict(state["value"])
        self.assertAlmostEqual(v(torch.zeros(1, S)).item(), 2, delta=0.2)
        base = 1_500_000_000 + 3 * 5_000_000
        self.assertEqual(seeds, [base, base + 100, base + 1000, base + 1100])
        self.assertEqual(sorted(set(seen[0]["index"].tolist())), list(range(8)))


class Training(unittest.TestCase):
    """main() on made-up games: what it learns, and that a stopped run goes on as if unbroken."""

    def train(self, folder, rows, *more):
        S, A = ppo.feature_dims()

        class Actor:
            returncode = 0
            def __init__(self, cmd, **_):
                Path(cmd[cmd.index("--out") + 1]).write_bytes(rows(int(cmd[cmd.index("--seed") + 1]), S, A))
            def communicate(self):
                return json.dumps({"matches": 4, "team0Wins": 2}) + "\n", None

        argv = ["x", "--run", folder, "--init", str(ROOT / "models/match/dmc.json"), "--actors", "1",
                "--matches", "4", "--top-k", "0", "--entropy", "0", "--lr", "1e-3", "--seed", "3", *more]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(ppo, "feature_dims", lambda: (S, A)), \
             mock.patch.object(ppo.subprocess, "Popen", Actor), mock.patch("sys.stdout", io.StringIO()):
            ppo.main()
        return S, A

    def test_choices_that_win_become_likelier(self):
        def rows(seed, S, A):  # the team that picks the first option wins, the other loses
            acts = np.zeros((2, A), np.uint8)
            acts[0, :40] = 255
            state = np.zeros(S, np.uint8)
            return b"".join(record(t, m, state, acts, (t + m) % 2, *([1.0, -1.0][(t + m) % 2],) * 2)
                            for m in range(4) for t in (0, 1))

        with tempfile.TemporaryDirectory() as d:
            S, A = self.train(d + "/r", rows, "--max-iters", "1", "--epochs", "20", "--temperature", "10")
            acts = torch.zeros(2, A)
            acts[0, :40] = 1
            def gap(path):
                q = dmc2.import_json(path)(torch.zeros(2, S), acts).detach()
                return (q[0] - q[1]).item()
            self.assertGreater(gap(Path(d) / "r/latest.json"), gap(ROOT / "models/match/dmc.json"))

    def test_a_resumed_run_equals_an_unbroken_one(self):
        def rows(seed, S, A):
            rng = np.random.default_rng(seed)
            return b"".join(record(t, m, rng.integers(0, 256, S, np.uint8), rng.integers(0, 256, (3, A), np.uint8),
                                   int(rng.integers(3)), float(rng.normal()), float(rng.normal()), logp=np.log(1 / 3))
                            for m in range(4) for t in (0, 1, 0, 1))

        with tempfile.TemporaryDirectory() as d:
            same = ("--state-every", "2", "--minibatch", "5")
            self.train(d + "/whole", rows, "--max-iters", "4", *same)
            self.train(d + "/parts", rows, "--max-iters", "2", *same)
            self.train(d + "/parts", rows, "--max-iters", "4", *same, "--resume")
            whole, parts = (torch.load(f"{d}/{k}/state.pt", weights_only=True) for k in ("whole", "parts"))
            for net in ("policy", "value"):
                for k, v in whole[net].items():
                    self.assertTrue(torch.equal(v, parts[net][k]), f"{net} {k}")
            self.assertEqual((Path(d) / "whole/latest.json").read_text(), (Path(d) / "parts/latest.json").read_text())
            logs = [[r.split(",")[:3] + r.split(",")[4:] for r in (Path(d) / k / "train_log.csv").read_text().splitlines()]
                    for k in ("whole", "parts")]  # but for the seconds
            self.assertEqual(*logs)


class Version1(unittest.TestCase):
    def test_from_version1_scores_alike(self):
        path = ROOT / "models/selfplay-phase6.json"
        d = json.loads(path.read_text())
        s1, a1 = d["state_dim"], d["action_dim"]
        S, A = ppo.feature_dims()
        one, two = dmc.import_json(path), dmc2.from_version1(path, S, A)
        g = torch.Generator().manual_seed(0)
        s, a = torch.rand(20, S, generator=g), torch.rand(20, A, generator=g)
        self.assertTrue(torch.allclose(one(s[:, :s1], a[:, :a1]), two(s, a), atol=1e-4))


if __name__ == "__main__":
    unittest.main()
