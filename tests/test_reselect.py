"""固定首档、复核成本、真实观测隔离以及路径证明。"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks.horizon_paths import ENV, advance
from benchmarks.reselect_paths import check_item, complete, replay
from benchmarks.root_audit import horizons
from experiments import reselect as study
from scenarios.shocks import Buffer


class ReselectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.late = horizons(ENV)[1]

    def test_select_different_physical_action(self):
        rows = [
            dict(cmd=c, priority=p, A=v, tail={})
            for c, p, v in [(2, 1, 0.3), (0, 3, 0.1), (0, 2, 0.1), (-1, 0.5, 0.5), (-2, 0, 0.8)]
        ]
        self.assertEqual(study.picks(rows), [1, 3])
        log = dict(free=[dict(index=1, delta=-0.3), dict(index=3, delta=0.1)], fixed=[])
        np.testing.assert_allclose(
            study.values(rows, study.used(log, "C")), [0.3, -0.2, -0.2, 0.5, 0.8]
        )
        np.testing.assert_allclose(
            study.values(rows, study.used(log, "D")), [0.3, -0.2, -0.2, 0.6, 0.8]
        )
        self.assertEqual(study.picks([rows[-1]]), [])

    def test_repair_keeps_first_three(self):
        s = (-1, -1, 6)
        prefix = [2, 2, -2, 1, 2, -1, -1, -2]
        self.assertEqual(replay(s, prefix, self.late), ((-12, 0, 14), 10))
        proof = complete(s, prefix[:3], self.late)
        self.assertEqual(proof[:4], [2, 2, -2, 2])
        self.assertIsNone(replay(s, proof, self.late)[1])

    def test_full_charge_and_frozen_first(self):
        env = Buffer(171101)
        p = SimpleNamespace(boundary=SimpleNamespace(env=env))
        s = (0, 0, 6)
        env.s = np.array(s, float)
        env.steps = 6
        env.noise = None
        row = dict(cmd=2, tail=dict(seq=[2, 2], mass=0.5))
        y = advance(s, 2)
        leaf = advance(y, -1)
        plan = dict(cmd=-1, cost=90, paths=[[[0, 0, 1]] * 3] * 3, score=-0.7)
        with patch.object(study, "independent", side_effect=[plan, plan]):
            z = study.rethink(p, [row], 0, 182, {})
        self.assertEqual(z["seq"], [2, -1])
        self.assertEqual(tuple(z["arrived"]), leaf)
        self.assertEqual(z["cost"], 182)
        self.assertAlmostEqual(z["delta"], -0.35 * ENV.gamma**2)
        check_item(s, row, z, 182, self.late)
        cache = {y: plan, leaf: plan}
        for room in (0, 1, 90, 91, 92, 181):
            z = study.rethink(p, [row], 0, room, cache)
            self.assertEqual((z["status"], z["cost"], z["delta"]), ("limit", room, 0.0))
            check_item(s, row, z, room, self.late)
        self.assertEqual(tuple(env.s), s)
        self.assertEqual(env.calls, 0)

    def test_failure_is_charged_once(self):
        env = Buffer(171101)
        env.s = np.array([-12, 0, 14], float)
        p = SimpleNamespace(boundary=SimpleNamespace(env=env))
        row = dict(cmd=2, tail=dict(seq=[2, 0, 2], mass=0.5))
        z = study.rethink(p, [row], 0, 300, {})
        self.assertEqual(z["status"], "failed")
        self.assertEqual(z["cost"], 1)
        self.assertEqual(z["delta"], -0.5 * env.gamma)
        check_item(tuple(env.s), row, z, 300, self.late)
