"""独立小图、留出样本和带有外部扰动的同初态验证。"""

import unittest
from copy import deepcopy
from importlib.util import find_spec

import numpy as np

from namp import CrossConfig, RiskConfig
from namp.graph import DEAD, FAIL, GOAL, Model, Row, discounted_coefficients, move
from namp.uncertainty import backup, estimates
from scenarios.shocks import Buffer, Cascade, Pendulum, Servo


def model(first, second, cost=0.0, source=None):
    law = {(first, 1): 1.0}
    row = Row(
        (0.0,), law, discounted_coefficients(law, 0.9), cost, {}, set(), {(second, 1): 1.0}
    )
    graph = Model([{}], [[row]], [0], [(0,)], source_exp=source)
    graph.variance = {}
    return graph


class BackupTest(unittest.TestCase):
    def test_incoming_failure_contributes_before_root_penalties(self):
        g = model(GOAL, FAIL, 0.02)
        self.assertAlmostEqual(estimates(g, 0, RiskConfig(), 0.9)[0], 0.88)
        self.assertAlmostEqual(estimates(g, 0, CrossConfig(), 0.9)[0], -0.02)
        for _ in range(3):
            backup(g, 0, CrossConfig(), 0.9)
            self.assertAlmostEqual(g.read(0), -0.02)
        self.assertAlmostEqual(g.scores(0)[0], 0.88)
        self.assertAlmostEqual(estimates(model(FAIL, GOAL), 0, CrossConfig(), 0.9)[0], -0.9)

    def test_outside_and_reward(self):
        edge = move((0,), (1,))
        g = model(GOAL, edge)
        g.store[(1,)] = 0.2
        g.rows[0][0].validation_rewards[(edge, 1)] = 0.06
        self.assertAlmostEqual(estimates(g, 0, CrossConfig(), 0.9)[0], (0.9 + 0.18 + 0.06) / 2)

    def test_boundary_and_legacy(self):
        self.assertEqual(estimates(model(DEAD, FAIL), 0, CrossConfig(), 0.9)[0], 0)
        self.assertEqual(
            estimates(model(GOAL, FAIL, source=(0,)), 0, CrossConfig(), 0.9)[0], 0.9
        )
        self.assertEqual(
            estimates(model(GOAL, FAIL), 0, CrossConfig(cross_weight=0.0), 0.9)[0], 0.9
        )
        for bad in (1.01, -0.1, float("nan")):
            with self.assertRaises(ValueError):
                CrossConfig(cross_weight=bad)


class SimulationTest(unittest.TestCase):
    def test_planning_has_no_access_to_random_tape(self):
        for make in (Buffer, Cascade, Servo, Pendulum):
            e = make(155001)
            shadow = deepcopy(e)
            other = deepcopy(e)
            other.noise[:] = 1
            e.noise[:] = -1
            for u in e.actions:
                np.testing.assert_array_equal(e.predict(e.s, u), other.predict(other.s, u))
            self.assertEqual(e.steps, 0)
            self.assertFalse(np.array_equal(e.step([0]), other.step([0])))
            twin = make(155001)
            for u in twin.actions:
                twin.predict(twin.s, u)
            np.testing.assert_array_equal(shadow.step([0.5]), twin.step([0.5]))

    @unittest.skipUnless(find_spec("mujoco"), "needs mujoco for replay dependencies")
    def test_exact_last_and_penultimate(self):
        from benchmarks.learning import exact

        env = Buffer(0)
        table = exact()
        self.assertEqual(len(table), 25 * 9 * 24)
        for t in (22, 23):
            for x, y in [(11, 2), (-12, -4), (0, 0)]:
                for i, (u,) in enumerate(env.actions):
                    q = 0.0
                    for z, p in zip(env.shocks, env.probabilities):
                        e = deepcopy(env)
                        e.steps = t
                        e.s = np.array([x, y, t], float)
                        e.noise[t] = z
                        s = e.step([u])
                        v = e.event(s) or e.waypoint_reward(s)
                        if t == 22 and not e.event(s):
                            v += max(table[tuple(s)])
                        q += p * e.gamma * v
                    self.assertAlmostEqual(q, table[x, y, t][i])

    @unittest.skipUnless(find_spec("mujoco"), "needs mujoco for replay dependencies")
    def test_split_config_and_source(self):
        from experiments.learning import CFG, STREAMS, TASKS, TEST, donor, read, transfer
        from experiments.probes import PREFERENCE

        samples = [*TEST, *PREFERENCE, *STREAMS["a"], *STREAMS["b"]]
        self.assertEqual(len(set(samples)), len(samples))
        self.assertFalse(CFG.verify_unknown or CFG.guard_horizon or CFG.use_b)
        for t, (make, _) in TASKS.items():
            env = make(TEST[0])
            self.assertFalse(
                hasattr(env, "root_reward_width") or hasattr(env, "failure_bounds")
            )
            for g in STREAMS:
                old = read(donor(t, g))
                self.assertEqual(dict(transfer(t, g), identity=old["identity"]), old)
