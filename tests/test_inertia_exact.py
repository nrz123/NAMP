"""独立检查运动学、吸收边界、有限时域计数和历史存档。"""

import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("mujoco"):
    from benchmarks.inertia_exact import batch, scalar_values, values
    from experiments.inertia import CASES, TRAIN, environment, group


@unittest.skipUnless(find_spec("mujoco"), "needs mujoco")
class InertiaTest(unittest.TestCase):
    def test_strata(self):
        self.assertTrue(set(CASES).isdisjoint(TRAIN))
        for label in ("approach", "flank", "brake"):
            self.assertEqual(sum(group(i) == label for i in CASES), 16)
        for i in CASES:
            env = environment(i)
            self.assertFalse(env.event(env.s))
            self.assertEqual(env.training_identity()["task"], "Inertia2D")

    def test_batch_against_mujoco(self):
        rng = np.random.default_rng(413)
        env = environment(145102)
        states = rng.uniform([-0.9, -2.1, -3, -3], [8.9, 2.1, 3, 3], (1024, 4))
        actions = rng.uniform(-1, 1, (1024, 2))
        states[:4] = [[7.8, 0, 0, 0], [4.4, 0.42, 5, 0], [8.95, 0, 1, 0], [5.3, -1, 0, 0]]
        actions[:4] = 0
        expected = np.array([env.predict(s, a) for s, a in zip(states, actions)])
        got, event = batch(env, states, actions)
        np.testing.assert_allclose(expected, got, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(event, [env.event(x) for x in expected])
        self.assertEqual(list(event[:4]), [1, -1, -1, 0])

    def test_exact_and_pruning(self):
        for case in (145101, 145102, 145103, 145104, 145107, 145113):
            env = environment(case)
            for h in (1, 3, 4):
                exact, n = scalar_values(env, h)
                q, m = values(env, h)
                self.assertEqual(m, n)
                np.testing.assert_array_equal(q, exact)
                pruned, _ = values(env, h, "bound")
                np.testing.assert_array_equal(pruned, exact)
                _, calls = values(env, h, "beam", 850)
                self.assertLessEqual(calls, 850)
                self.assertEqual(env.steps, 0)

    def test_failure_is_not_timeout(self):
        for case, expected in [(145104, -0.97), (145101, 0)]:
            env = environment(case)
            for method in ("all", "bound"):
                q, _ = values(env, 6, method)
                self.assertEqual(max(q), expected)
