"""Flight233 exclusion paths and budget-neutral alternative directions."""

from unittest import TestCase

import numpy as np

from benchmarks.flight233_post import Offset, Post
from experiments import flight226, flight233
from experiments.flight203 import Limited
from namp.continuity import Trial
from scenarios.flight_guidance import FlightGuidance


class PostTests(TestCase):
    def test_post_substeps_and_unlabelled_motion_cache(self):
        env = Post(226107, "forward")
        x = np.zeros(12)
        axis = env.goal[:2] / 3.6
        x[:2] = env.post - 0.55 * axis
        x[6:8] = 8 * axis
        clear = x.copy()
        clear[:2] += np.array([-axis[1], axis[0]])
        a = (0.0,) * 4
        begin = env.calls
        single = env.predict(x, a)
        batch = env.predict_many([x, clear], [a, a])
        path, _ = env.predict_paths([x], [a], (0, 1, 2))
        self.assertEqual(env.calls - begin, 4)
        self.assertGreater(env.clearance(path[0, -1]), 0)
        events = env.path_events(path)[0]
        np.testing.assert_allclose(single, path[0, np.flatnonzero(events < 0)[0]])
        np.testing.assert_allclose(single, batch[0])
        self.assertEqual(env.event(single), -1)
        self.assertEqual(env.event(batch[1]), 0)
        path += clear - x
        self.assertTrue(np.all(env.path_events(path) == 0))
        np.testing.assert_allclose(path[0, -1], batch[1])
        env.s = x.copy()
        env.step(a)
        self.assertEqual(env.event(env.s), -1)

    def test_offset_keeps_physics_and_does_not_tell_guidance_the_side(self):
        for seed in (226107, 226108):
            env = Offset(seed, "forward")
            orig = Limited(seed, "forward")
            np.testing.assert_array_equal(env.s, orig.s)
            np.testing.assert_array_equal(env.wind, orig.wind)
            self.assertAlmostEqual(np.linalg.norm(env.post - env.goal[:2] / 2), 0.35)
            x = np.zeros(12)
            x[:2] = env.post
            self.assertEqual(env.anchor_distances(x)[1], (0.0, -1.0))
            self.assertEqual(env.region_anchor_box(x - 0.01, x + 0.01), -1.0)
            self.assertIsNone(env.region_anchor_box(x - 0.5, x + 0.5))
            for side in (-1, 0, 1):
                self.assertEqual(
                    FlightGuidance(env).control(env.s, 16, side),
                    FlightGuidance(orig).control(orig.s, 16, side),
                )

    def test_bends_return_to_goal_feedback(self):
        env = Post(226107, "forward")
        guidance = FlightGuidance(env)
        trial = Trial(0, 16, "bend", state=env.s, side=1)
        trial.path = [None] * 3
        self.assertEqual(trial.control(guidance), guidance.control(env.s, 13, 1))
        trial.path.append(None)
        self.assertEqual(trial.control(guidance), guidance.control(env.s, 12))

    def test_diverse_choices_use_existing_slots(self):
        env = Post(226107, "forward")
        with self.assertRaises(ValueError):
            flight233.make(226106, env)
        p = flight233.make(226107, env, budget=flight226.Budget(depth=8), diverse=True)
        x, wind = env.s.copy(), env.wind.copy()
        env.begin()
        d = p.plan()
        self.assertIs(p.boundary.env, env)
        bends = {p.guidance.control(x, 8, side) for side in (-1, 1)}
        self.assertEqual(len(bends), 2)
        self.assertLessEqual(len(p.partial_controls), 10)
        self.assertTrue(bends <= set(p.partial_controls))
        self.assertLessEqual(d.verification["continuation"]["calls"], p.tail_cap)
        self.assertLessEqual(p.metrics["review_calls"] + p.metrics["review_reused"], 112)
        self.assertTrue(all(c["mass_error"] < 1e-9 for c in p.chain_cache.values()))
        np.testing.assert_array_equal(env.s, x)
        np.testing.assert_array_equal(env.wind, wind)
