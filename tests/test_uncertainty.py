"""独立小图检查均值和不确定性。仿真组另用精确可达性检验边界。"""

import unittest
from collections import Counter
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np

from namp import RiskConfig
from namp.graph import DEAD, FAIL, GOAL, UNKNOWN, Model, Row, discounted_coefficients, move
from namp.uncertainty import backup, gain, inherit, mix, variance

CFG = RiskConfig()


def row(law, validation=None, n=2):
    return Row(
        (0,),
        law,
        discounted_coefficients(law, 0.9),
        0.0,
        {},
        set(),
        validation or law,
        samples=n,
    )


def graph(*rows):
    g = Model([{}], [list(rows)], [0], [(0,)])
    g.variance = {}
    return g


class UncertaintyTest(unittest.TestCase):
    def test_invalid_config(self):
        for kwargs in (
            dict(unknown_std=0),
            dict(dynamic_scales=False),
            dict(risk_weight=-0.1),
            dict(guard_horizon=1.5),
            dict(paired_feedback=False),
        ):
            with self.assertRaises((ValueError, TypeError)):
                RiskConfig(**kwargs)

    def test_disagreement_and_duplicate(self):
        self.assertAlmostEqual(mix(0.004, 0.004, 0, 0.4), 0.004)
        self.assertGreater(mix(0.004, 0.004, 0.2, 0.4), 0.004)
        w = gain(0.004, 0.004, -0.05, 1, 1, CFG)
        self.assertAlmostEqual(gain(0.004, 0.004, 0.05, 1, 1, CFG), w / 2)
        for args in (
            (0.004, 0.04, -0.05, 1, 1),
            (0.004, 0.004, -0.2, 1, 1),
            (0.004, 0.004, -0.05, 0.2, 1),
            (0.004, 0.004, -0.05, 1, 10),
        ):
            self.assertLess(gain(*args, CFG), w)

    def test_known_unknown_and_outside(self):
        for event in (GOAL, FAIL, DEAD):
            self.assertEqual(variance(graph(row({(event, 1): 1.0})), 0, 0, CFG, 0.9), 0)
        edge = move((0,), (1,))
        g = graph(row({(edge, 2): 1.0}))
        self.assertAlmostEqual(variance(g, 0, 0, CFG, 0.9), 0.9**4 * CFG.unknown_std**2)
        g.store[(1,)] = 0
        g.variance[(1,)] = 0
        self.assertEqual(variance(g, 0, 0, CFG, 0.9), 0)

    def test_support_holdout_and_inference(self):
        law = {(GOAL, 1): 0.5, (FAIL, 1): 0.5}
        g = graph(row(law), row(law, n=4), row(law, {(FAIL, 1): 1.0}), row(law))
        g.rows[0][3].inferred = True
        v = [variance(g, 0, j, CFG, 0.9) for j in range(4)]
        self.assertAlmostEqual(v[0], 0.9**2 / 2)
        self.assertAlmostEqual(v[1], v[0] / 2)
        self.assertGreater(min(v[2:]), v[0])

    def test_conservative_choice_saves_unpenalized_mean(self):
        uncertain = row({(GOAL, 1): 0.55, (FAIL, 1): 0.45})
        g = graph(uncertain, row({(UNKNOWN, 1): 1.0}))
        self.assertGreater(g.scores(0)[0], 0)
        self.assertEqual(backup(g, 0, CFG, 0.9), 1)
        self.assertEqual(g.read(0), 0)
        g = graph(uncertain)
        for _ in range(4):
            backup(g, 0, CFG, 0.9)
            self.assertAlmostEqual(g.read(0), 0.09)
            self.assertAlmostEqual(g.variance[(0,)], 0.99 * 0.9**2 / 2)

    def test_first_injection_and_sign_conflict(self):
        g = graph(row({(UNKNOWN, 1): 1.0}))
        p = graph(row({(GOAL, 1): 1.0}))
        backup(p, 0, CFG, 0.9)
        planner = SimpleNamespace(c=CFG, metrics=Counter())
        inherit(planner, g, 0, p, 0, 1, 0)
        self.assertTrue(0 < g.read(0) < 0.9 * CFG.scale_decay)
        g.store[(0,)] = -0.12
        inherit(planner, g, 0, p, 0, 1, 1)
        self.assertTrue(-0.12 < g.read(0) < 0)
        self.assertEqual(planner.metrics["opposite_transfers"], 1)


@unittest.skipUnless(find_spec("mujoco"), "needs mujoco")
class RiskSimulationTest(unittest.TestCase):
    def test_tasks_and_donors(self):
        from experiments.risk import STREAMS, TASKS, TEST, donor, read, transfer

        for t, (make,) in TASKS.items():
            env = make(TEST[0])
            self.assertEqual(env.look, 6)
            self.assertTrue(hasattr(env, "root_reward_width"))
            for stream, seeds in STREAMS.items():
                self.assertFalse(set(seeds) & set(TEST))
                src = read(donor(t, stream))
                self.assertEqual(dict(transfer(t, stream), identity=src["identity"]), src)

    def test_outer_bound_is_one_sided(self):
        from benchmarks.horizon_lp import feasible
        from experiments.risk import TASKS, TEST

        count = 0
        for t in ("flood", "wheel"):
            env = TASKS[t][0](TEST[0])
            while env.steps < env.limit and not env.event(env.s):
                before = env.s.copy()
                h, q = env.failure_bounds(
                    env.actions, min(16, env.limit - env.steps), env.gamma
                )
                np.testing.assert_array_equal(env.s, before)
                for u, d, v in zip(env.actions, h, q):
                    if d:
                        count += 1
                        self.assertLess(v, 0)
                        self.assertFalse(feasible(env, env.predict(env.s, u), d - 1))
                    else:
                        self.assertEqual(v, np.inf)
                env.step([0])
        self.assertGreater(count, 0)
