"""独立对照必须共享动力学、奖励、终止判据和逐轨迹计费。"""

import unittest
from dataclasses import replace
from importlib.util import find_spec

import numpy as np

if find_spec("mujoco"):
    from experiments.flight_comparison import CASES, environment
    from experiments.shooting import optimize, predict, rewards, rollout


@unittest.skipUnless(find_spec("mujoco"), "needs mujoco")
class FlightComparisonTest(unittest.TestCase):
    def test_matched_scenarios(self):
        for case in CASES:
            a, c = environment(case, "namp")
            b, d = environment(case, "single")
            self.assertEqual(a.description(), b.description())
            self.assertEqual(replace(c, max_scales=1), d)
            self.assertEqual(c.max_scales, 4)
            self.assertEqual(a.gamma, 0.97)

    def test_oracle_and_reward(self):
        rng = np.random.default_rng(128)
        for case in CASES[:3]:
            env, _ = environment(case, "namp")
            env.step([0.6, -0.5])
            for i in range(1, env.limit):
                x = i / 2
                s = rng.uniform([-2, 0, -1.05, -3, -3, -5], [2, 4, 1.05, 3, 3, 5], (9, 6))
                if x + 0.5 in env.planes:
                    s[:4, :2] = env.planes[x + 0.5]
                    s[:4, 2:] *= 0.15
                a = rng.uniform(-1, 1, (len(s), 2))
                expected = np.array([env.predict(np.r_[x, st], act) for st, act in zip(s, a)])
                following = predict(env, x, s, a)
                np.testing.assert_allclose(following, expected[:, 1:], atol=1e-11, rtol=0)
                reward, done = rewards(env, x + 0.5, following)
                np.testing.assert_allclose(
                    reward,
                    [env.event(t) or env.waypoint_reward(t) for t in expected],
                    rtol=0,
                    atol=1e-11,
                )
                np.testing.assert_array_equal(done, [bool(env.event(t)) for t in expected])

    def test_absorption_and_counts(self):
        env, _ = environment(CASES[0], "namp")
        rng = np.random.default_rng(7)
        sequences = rng.uniform(-1, 1, (64, 8, 2))
        scores, calls = rollout(env, sequences)
        exact = []
        for seq in sequences:
            state = env.s
            value = 0
            for j, a in enumerate(seq):
                state = env.predict(state, a)
                value += env.gamma**j * (env.event(state) or env.waypoint_reward(state))
                if env.event(state):
                    break
            exact.append(value)
        self.assertEqual(calls, env.calls)
        self.assertLess(calls, 64 * 8)
        np.testing.assert_allclose(scores, exact, atol=1e-11, rtol=0)
        for kind in ("cem", "mppi"):
            u, n = optimize(env, kind, 96, np.zeros((8, 2)), rng)
            self.assertTrue(np.all(np.abs(u) <= 1))
            self.assertTrue(0 < n <= 3072)
        self.assertEqual(env.steps, 0)

    def test_paired_statistics(self):
        from benchmarks.flight_comparison import ARMS, compare, holm

        np.testing.assert_allclose(holm([0.025, 0.01, 0.02]), [0.04, 0.03, 0.04])
        rows = {(a, i): dict(reason="goal", passed=6, gates=6) for i in CASES for a in ARMS}
        for i in CASES[:6]:
            rows["single", i] = dict(reason="radius", passed=5, gates=6)
        results = compare(rows)
        self.assertEqual(results[0]["p"], 2 / 64)
        self.assertEqual(results[0]["p_holm"], 6 / 64)
        self.assertEqual(results[1]["p"], 1.0)
        self.assertEqual(results[0]["namp_only"], 6)
        self.assertEqual(results[0]["more"], 6)
        self.assertIsNone(results[-1]["p_holm"])

    def test_witness_requires_safe_execution(self):
        from benchmarks.flight_witness import verify

        env, _ = environment(CASES[0], "namp")
        actions = np.zeros((env.limit, 2))
        self.assertNotEqual(verify(CASES[0], actions)["outcome"], "goal")
        with self.assertRaises(AssertionError):
            verify(CASES[0], actions[:-1])
        actions[0, 0] = 1.01
        with self.assertRaises(AssertionError):
            verify(CASES[0], actions)


class PowerTest(unittest.TestCase):
    def test_exact_power(self):
        from benchmarks.flight_power import power

        # alpha = 0.05 / 3 时，至少需要 7 个方向一致的不一致对才能拒绝。
        self.assertEqual(power(6, 1, 0), 0.0)
        self.assertEqual(power(7, 1, 0), 1.0)
        self.assertAlmostEqual(power(7, 0.3, 0.1), 0.3**7 + 0.1**7)
        self.assertAlmostEqual(power(24, 0.3, 0.1), power(24, 0.1, 0.3))
