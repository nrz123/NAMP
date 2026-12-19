"""格内均匀采样、动作配对和跨批次复用。"""

import unittest
from unittest.mock import patch

import numpy as np

from namp import Config, sampling
from namp.planner import Planner
from scenarios.tanks import Dual


class SamplingTest(unittest.TestCase):
    def setUp(self):
        self.planner = Planner(Dual(435100), Config(seed=311))
        self.sim = self.planner.boundary
        self.root = self.sim.root()

    def test_uniform_cell_and_fixed_phase(self):
        # 检查两组样本。均匀偏移的方差为 1/12，旧高斯采样约为 1/36。
        point = self.sim.point(self.root)
        with patch("namp.sampling._historical_offsets", side_effect=AssertionError):
            groups = sampling.bank(self.planner, self.root, 2048)
        for group in groups:
            self.assertTrue(all(self.sim.point(k) == point for k in group))
            coords = np.array([self.sim.local(k) for k in group])
            np.testing.assert_allclose(coords[:, 2], self.sim.local(self.root)[2])
            offsets = coords[:, :2] - point[:2]
            np.testing.assert_allclose(offsets.mean(axis=0), 0, atol=0.025)
            np.testing.assert_allclose(offsets.var(axis=0), 1 / 12, atol=0.009)
        self.assertNotEqual(*groups)

    def test_reuse_and_extend(self):
        first = sampling.bank(self.planner, self.root)
        self.assertIs(first, sampling.bank(self.planner, first[0][0]))
        larger = sampling.bank(self.planner, self.root, 8)
        for old, new in zip(first, larger):
            self.assertEqual(new[:4], old)
            self.assertEqual(len(new), 8)
        self.assertEqual(self.planner.metrics["uniform_source_draws"], 16)

    def test_reject_and_refill(self):
        # 第一个样本无法还原，第二个落入别的格。两者都必须补抽。
        realize = self.sim.realize
        other = realize(self.sim.local(self.root) + [1, 0, 0])
        rejected = [other, None]

        def try_realize(x):
            return rejected.pop() if rejected else realize(x)

        with patch.object(self.sim, "realize", try_realize):
            groups = sampling.bank(self.planner, self.root)
        self.assertEqual(self.planner.metrics["uniform_chart_rejections"], 2)
        for group in groups:
            self.assertEqual(len(group), 4)
            self.assertNotIn(other, group)
            self.assertNotIn(None, group)

    def test_repeated_visits_keep_full_cell(self):
        p = self.planner
        action = p.actions[0]
        for _ in range(p.c.evidence_min + 1):
            sampling.raw_row(p, self.root, action)
            sampling.record_transition(p, self.root, action, self.root)
        self.assertFalse(p.offsets)
        self.assertEqual(p.metrics["uniform_cells"], 1)
        self.assertEqual(p.observations[self.sim.point(self.root)], 1)
