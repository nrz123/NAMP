"""R141 的可逆状态、门中心与下一门的联动、训练流和留出集隔离。"""

import unittest
from copy import deepcopy
from importlib.util import find_spec

import numpy as np

if find_spec("mujoco"):
    from experiments.flight_turns import (
        CASES,
        GROUPS,
        PILOT,
        RETEST,
        SOURCE,
        TRAIN,
        schedule,
        setup,
        target,
    )
    from namp.planner import Planner
    from namp.training import training_session


@unittest.skipUnless(find_spec("mujoco"), "needs mujoco")
class FlightTurnsTest(unittest.TestCase):
    def test_round_trip_and_gate_maxima(self):
        for case in CASES:
            old, _ = setup(case, "gust", "error")
            env, cfg = setup(case, "gust", "turn36")
            self.assertEqual(env.description(), old.description())
            self.assertEqual(env.training_identity(), old.training_identity())
            self.assertEqual((cfg.budget, cfg.budget_cap), (28, 36))
            self.assertEqual(
                (cfg.depth, cfg.max_scales, cfg.root_extra_iterations), (24, 4, 10)
            )
            self.assertTrue(cfg.paired_feedback and cfg.fit and cfg.verify_unknown)
            copy = deepcopy(env)
            for x in np.arange(0, 10.1, 0.5):
                s = env.s.copy()
                s[0] = x
                np.testing.assert_allclose(env.feature_to_state(env.feat(s)), s, atol=1e-12)
                self.assertEqual(copy.curve(x), env.curve(x))
            for x, y, z in env.gates:
                yr, zr, vy, vz, bank = env.curve(x)
                np.testing.assert_allclose([yr, zr], [y, z])
                state = np.array([x, y, z, bank, vy, vz, 0])
                self.assertAlmostEqual(env.waypoint_reward(state), 0.30)
                state[4] += 1
                self.assertLess(env.waypoint_reward(state), 0.30)
                state[4] = vy
                state[1] += 0.3
                self.assertLess(env.waypoint_reward(state), 0.30)
                state[1] = y + env.half_width
                self.assertEqual(env.waypoint_reward(state), 0.0)

    def test_next_gate_changes_the_current_target(self):
        p = (0, 0, 2)
        gate = (2, 0.6, 2.4)
        near = target(2, (gate, (3.5, -0.6, 1.6)), p)
        far = target(2, (gate, (4.5, -0.6, 1.6)), p)
        self.assertEqual(near[:2], far[:2])
        self.assertLess(near[2], far[2])
        self.assertLess(near[3], far[3])
        self.assertGreater(near[4], 0)
        self.assertLessEqual(near[4], 0.48)

    def test_checkpoint_and_schedule(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        self.assertTrue(set(i for i, _ in TRAIN).isdisjoint(set(CASES) | set(PILOT)))
        self.assertTrue(set(PILOT).isdisjoint(CASES))
        self.assertTrue(set(RETEST) <= set(CASES))
        self.assertEqual(len(set(schedule())), 2 * len(CASES) * len(GROUPS) + 2 * len(PILOT))
        env, cfg = setup(141051, "gust", "turn72")
        self.assertEqual((cfg.budget, cfg.budget_cap), (56, 72))
        planner = Planner(env, cfg)
        with (
            TemporaryDirectory() as tmp,
            training_session(planner, Path(tmp) / "test.gz", source=SOURCE) as (info, _),
        ):
            self.assertTrue(info["loaded"])
            self.assertEqual(info["before"]["branches"], 324)
            self.assertEqual(info["before"]["visits"], 2326)
            self.assertEqual(info["before"]["c_updates"], 2990)
