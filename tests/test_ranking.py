"""双向校正、多时距反馈、更新时序和旧存档的隔离约束。"""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from namp import CrossConfig, RankingConfig, run_episode, trajectory
from namp.attention import AttentionPriorC, SparseChain
from namp.graph import FAIL, GOAL, Model, Row, discounted_coefficients
from namp.puct import PUCT
from namp.search import Credit
from namp.uncertainty import estimates
from scenarios.shocks import Drift, Thermal


class TrajectoryTest(unittest.TestCase):
    def test_symmetric_estimates_preserve_cost(self):
        def q(a, b, cfg):
            law = {(a, 1): 1.0}
            r = Row(
                (0.0,), law, discounted_coefficients(law, 0.9), 0.02, {}, set(), {(b, 1): 1.0}
            )
            g = Model([{}], [[r]], [0], [(0,)])
            return estimates(g, 0, cfg, 0.9)[0]

        for first, second in ((GOAL, FAIL), (FAIL, GOAL)):
            self.assertAlmostEqual(q(first, second, RankingConfig()), -0.02)
        self.assertAlmostEqual(q(FAIL, GOAL, CrossConfig()), -0.92)
        self.assertAlmostEqual(q(GOAL, GOAL, RankingConfig()), 0.88)

    def test_late_failure_reverses_the_preference(self):
        h, d, gap = trajectory.contrast([0.1] * 4 + [-1.0], [0.09] * 24, 24, 0.97, 4)
        self.assertEqual(h, [4, 8, 16, 24])
        self.assertGreater(d[0], 0)
        self.assertLess(gap, 0)
        self.assertAlmostEqual(gap, np.mean(d))
        self.assertAlmostEqual(d[1], d[0] - 0.97**5 - sum(0.09 * 0.97**i for i in range(5, 9)))

    def test_short_tail_and_absorption(self):
        h, d, gap = trajectory.contrast([-1.0], [0.0] * 8, 8, 0.5, 4)
        self.assertEqual(h, [4, 8])
        self.assertEqual(d, [-0.5, -0.5])
        self.assertEqual(gap, -0.5)
        self.assertEqual(trajectory.contrast([0.0], [0.0], 1, 0.8, 4), ([1], [0.0], 0.0))
        with self.assertRaises(ValueError):
            trajectory.contrast([], [-1.0], 1, 0.8, 4)

    def test_rank_gradient_sign_and_ties(self):
        cfg = RankingConfig()
        x = SparseChain((9,), (((4,), 1.0), ((5,), 0.2)))
        target = torch.tensor([1.0, 0.0], dtype=torch.double)
        c = Credit(
            PUCT.empty(2),
            x,
            torch.arange(2),
            target,
            np.array([1]),
            (1, np.array([2])),
            x.matrix,
        )
        for sign in (-1, 1):
            net = AttentionPriorC(1, 9, 73)
            net.rank_pair(c, sign * cfg.rank_min, cfg)
            self.assertFalse(net.updates)
            before = net.prior(x.matrix, heads=c.heads)[0]
            net.rank_pair(c, sign * cfg.rank_scale, cfg)
            after = net.prior(x.matrix, heads=c.heads)[0]
            self.assertGreater(float(sign * (after - before)), 0)
            self.assertEqual(net.updates[0]["weight"], 0.5)

    def test_settle_after_all_rollouts_and_restore(self):
        # 极短的完整回合只用来检查写入顺序。正式实验从未调用 initialize。
        class Tiny(Thermal):
            limit = 3

        cfg = RankingConfig(
            depth=2,
            budget=2,
            budget_cap=2,
            max_scales=2,
            value_iterations=2,
            root_extra_iterations=0,
            probes=3,
        )
        seen = []
        original = trajectory.simulate

        def compare(p, level, chosen):
            self.assertFalse(p.C.updates)
            self.assertFalse(any(n.visits.sum() for n in p.tree.values()))
            seen.append(p.boundary.env.steps)
            return original(p, level, chosen)

        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "s.gz"
            with patch.object(trajectory, "simulate", compare):
                r = run_episode(Tiny(1), file, cfg, initialize=True)
            self.assertEqual(seen, [0, 1, 2])
            self.assertEqual(r["training"]["after"]["visits"], 6)
            self.assertEqual(r["training"]["after"]["branches"], 1)
            second = run_episode(Tiny(2), file, cfg)
            self.assertEqual(second["training"]["before"], r["training"]["after"])

    def test_nominal_model_and_validation(self):
        for make in (Drift, Thermal):
            a, b = make(3), make(3)
            a.noise[:] = 1
            b.noise[:] = -1
            np.testing.assert_array_equal(a.predict(a.s, [0]), b.predict(b.s, [0]))
            self.assertFalse(np.array_equal(a.step([0]), b.step([0])))
        for kwargs in (
            {"probes": 0},
            {"rank_scale": 0},
            {"rank_min": 0.002},
            {"rank_margin": -1},
        ):
            with self.assertRaises(ValueError):
                RankingConfig(**kwargs)

    @unittest.skipUnless(find_spec("mujoco"), "needs benchmark dependencies")
    def test_splits_and_same_stream_transfer(self):
        from experiments.ranking import (
            CFG,
            PREFERENCE,
            PREVIOUS,
            STREAMS,
            TASKS,
            TEST,
            read,
            transfer,
        )

        seeds = [*STREAMS["a"], *STREAMS["b"], *TEST, *PREFERENCE]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertFalse(CFG.use_b or CFG.guard_horizon or CFG.verify_unknown)
        for task, (make, donor) in TASKS.items():
            env = make(0)
            self.assertFalse(
                hasattr(env, "root_reward_width") or hasattr(env, "failure_bounds")
            )
            for group in STREAMS:
                old = read(PREVIOUS / group / donor / "learner.json.gz")
                new = transfer(task, group)
                self.assertEqual(dict(new, identity=old["identity"]), old)
