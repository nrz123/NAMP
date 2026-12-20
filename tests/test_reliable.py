"""R161。抽样与噪声不读取未来结果，复测不累计独立访问，旧 C 和树可以直接恢复。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from namp import RankingConfig, ReliableConfig, reliability, run_episode, trajectory
from namp.attention import AttentionPriorC, SparseChain
from namp.search import Credit
from scenarios.shocks import Thermal


class ReliableTest(unittest.TestCase):
    def test_schedule(self):
        cfg = ReliableConfig()
        rows = list(reliability.schedule(cfg, 132, 34, 6))
        self.assertEqual(rows, list(reliability.schedule(cfg, 132, 34, 6)))
        for k in (0, 3):
            self.assertEqual(sorted(r[0] for r in rows[k : k + 3]), [0, 1, 2])
        self.assertEqual(len({z for _, seeds, _ in rows for z in seeds}), 12)
        with self.assertRaises(ValueError):
            ReliableConfig(comparisons=1)

    def test_short_iteration_and_no_reference(self):
        d = SimpleNamespace(
            passes=[dict(priors=1), dict(priors=2)],
            credits=[SimpleNamespace(reference=True) for _ in range(3)],
        )
        for slot, index in [(1, 0), (2, 1), (0, 2)]:
            self.assertEqual(reliability.choose(d, slot, 18)[0], index)
        d.credits[1].reference = None
        self.assertNotEqual(reliability.choose(d, 2, 1)[0], 1)
        for credit in d.credits:
            credit.reference = None
        self.assertIsNone(reliability.choose(d, 1, 0))

    def test_repeated_outcomes(self):
        self.assertEqual(reliability.combine([0.0, 0.0, 0.0]), (0, 0))
        self.assertEqual(reliability.combine([1.0, -1.0, 0.0]), (0, 0))
        self.assertAlmostEqual(reliability.combine([1.0, 1.0, -1.0])[1], 1 / 9)
        self.assertAlmostEqual(reliability.combine([0.3, 0.0, 0.0])[1], 1 / 3)
        self.assertAlmostEqual(reliability.combine([-0.2] * 3)[1], 1.0)

    def test_noise_prefix(self):
        a, b = Thermal(1), Thermal(1)
        for env in (a, b):
            env.step([0.2])
            old = env.noise.copy()
            state = env.s.copy()
            env.resample_future(246)
            np.testing.assert_array_equal(env.s, state)
            self.assertEqual(env.noise[0], old[0])
            self.assertFalse(np.array_equal(env.noise, old))
        np.testing.assert_array_equal(a.noise, b.noise)

    def test_weight(self):
        x = SparseChain((9,), (((4,), 1.0),))
        credit = Credit(
            None,
            x,
            torch.arange(2),
            torch.tensor([1.0, 0.0], dtype=torch.float64),
            np.array([1]),
            (1, np.array([2])),
            x.matrix,
        )
        cfg = ReliableConfig()
        net = AttentionPriorC(1, 9, 73)
        net.rank_pair(credit, cfg.rank_scale, cfg, reliability=0.0)
        self.assertFalse(net.updates)
        net.rank_pair(credit, cfg.rank_scale, cfg, reliability=0.5)
        self.assertEqual(net.updates[0]["weight"], 0.5 * 0.25 * 0.5)

    def test_settle_once_and_resume(self):
        class Tiny(Thermal):
            limit = 3

        options = dict(
            depth=2,
            budget=2,
            budget_cap=2,
            max_scales=3,
            value_iterations=2,
            root_extra_iterations=0,
            probes=3,
        )
        calls = []
        original = trajectory.simulate

        def observe(p, index, credit):
            self.assertFalse(p.C.updates)
            calls.append((p.boundary.env.steps, index, p.boundary.env.noise.tolist()))
            return original(p, index, credit)

        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "prior.gz"
            target = Path(tmp) / "new.gz"
            prior = run_episode(Tiny(1), src, RankingConfig(**options), initialize=True)
            data = src.read_bytes()
            cfg = ReliableConfig(**options)
            with patch.object(trajectory, "simulate", observe):
                r = run_episode(Tiny(2), target, cfg, source=src)
            self.assertEqual(prior["training"]["after"], r["training"]["before"])
            self.assertEqual(src.read_bytes(), data)
            self.assertEqual(len(calls), 15)
            w = r["windows"][0]
            self.assertEqual(sorted(p["slot"] for p in w["pairs"]), [0, 1, 2])
            for i in (0, 5, 10):
                for j in (i, i + 2):
                    self.assertEqual(calls[j][2], calls[j + 1][2])
                    self.assertIsNone(calls[j][1])
                    self.assertIsNotNone(calls[j + 1][1])
            info = r["training"]
            self.assertEqual(info["after"]["visits"] - info["before"]["visits"], 6)
            self.assertLessEqual(len(w["updates"]), 3)
            self.assertEqual(
                run_episode(Tiny(3), target, cfg)["training"]["before"], info["after"]
            )


if __name__ == "__main__":
    unittest.main()
