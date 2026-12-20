"""核对长时域场景、存档身份、求解参考与失去可行性的步次。"""

import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("mujoco"):
    from dataclasses import asdict

    from benchmarks.horizon_lp import certificate, feasible, first_loss
    from benchmarks.horizon_witness import solve
    from benchmarks.horizons import control
    from experiments.diverse import CFG, PREVIOUS, read
    from experiments.horizons import TASKS, TEST, TRAIN, donor, transfer


@unittest.skipUnless(find_spec("mujoco"), "needs mujoco")
class LongTest(unittest.TestCase):
    def test_inheritance(self):
        self.assertEqual(asdict(CFG), read(PREVIOUS.parent / "portability148/config.json.gz"))
        self.assertFalse(set(TEST) & set(TRAIN))
        for t, (make, _) in TASKS.items():
            src = read(donor(t))
            state = transfer(t)
            self.assertEqual(state["identity"]["task"], make.__name__)
            self.assertEqual(dict(state, identity=src["identity"]), src)

    def test_phase_and_prediction(self):
        for make, _ in TASKS.values():
            for case in (*TRAIN, *TEST):
                env = make(case)
                self.assertFalse(env.event(env.s))
                start = env.s.copy()
                for a in env.actions:
                    target = env.predict(start, a)
                    self.assertTrue(np.all(np.isfinite(target)))
                    self.assertEqual(target[2], (start[2] + 1) % env.period)
                    self.assertEqual(
                        env.waypoint_reward(target),
                        0 if env.event(target) else 0.15 * env.score(target),
                    )
                np.testing.assert_array_equal(start, env.s)
                self.assertEqual(env.steps, 0)

    def test_margin_replayed(self):
        for make, _ in TASKS.values():
            env = make(149051)
            margin, controls = certificate(env, env.s, env.limit)
            lo, hi = np.asarray(env.bounds).T
            values = []
            for u in controls:
                s = env.step([u])[:2]
                values.append(np.min(np.minimum(s - lo, hi - s) / (hi - lo)))
            self.assertAlmostEqual(margin, min(values), places=7)

    def test_binary_search_matches_linear_scan(self):
        for t, (make, _) in TASKS.items():
            env = make(149052)
            self.assertIsNotNone(solve(env))
            path = control(t, "zero", 149052)["path"]
            loss, forced = first_loss(env, path)
            for i, s in enumerate(path[:loss], 1):
                self.assertEqual(feasible(env, s["state"], env.limit - i), i < loss)
            state = path[loss - 1]["state"]
            self.assertFalse(feasible(env, state, forced - 1))
            if forced > 1:
                self.assertTrue(feasible(env, state, forced - 2))

    def test_rolling_controls(self):
        for t, (make, _) in TASKS.items():
            for phase in ("zero", "greedy", "look3", "beam12"):
                r = control(t, phase, 149052)
                env = make(r["case"])
                for step in r["path"]:
                    self.assertFalse(env.event(env.s))
                    np.testing.assert_array_equal(env.step(step["action"]), step["state"])
                self.assertTrue(env.steps == env.limit or env.event(env.s))
