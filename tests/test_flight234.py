"""Feedback policies, paired alternatives, control budgets and execution ownership."""

import json
from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from benchmarks.flight233_post import Offset, Post
from benchmarks.flight234 import Gust
from benchmarks.flight234_reference import choose
from experiments import flight234
from namp.continuity import RoutePassage, Trial
from namp.graph import FAIL
from namp.interface import LIVE, face_row
from namp.route_feedback import Feedback, FeedbackPassage, commit, switch_reason
from namp.training import _encode
from scenarios.flight_guidance import RouteGuidance


class FeedbackTests(TestCase):
    def test_original_turn_clock_and_refresh(self):
        env = Post(226107, "still")
        g = RouteGuidance(env)
        f = Feedback(16, -1, 4)
        self.assertEqual(Feedback(*json.loads(_encode(f))), f)
        x = env.s.copy()
        x[7] -= 1.5
        self.assertNotEqual(f.action(g, env.s), f.action(g, x))
        for i in range(4):
            self.assertEqual(f.action(g, x, i), g.control(x, 16 - i, -1))
        self.assertEqual(f.action(g, x, 4), g.control(x, 12))
        self.assertEqual(f.advance().advance().advance().advance(), Feedback(12))
        self.assertIsNone(Feedback(1).advance())
        with self.assertRaises(IndexError):
            f.action(g, x, 16)
        for args in [(0,), (3, 1, 4), (2, 1, 0), (2, 0, 1)]:
            with self.assertRaises(ValueError):
                Feedback(*args)

    def test_advance_only_after_execution_of_the_same_control(self):
        p = SimpleNamespace(metrics=Counter())
        d = SimpleNamespace(
            action=(1,),
            verification={
                "continuation": {"policy": Feedback(12, -1, 3), "route": ((1,), (2,), (3,))}
            },
        )
        commit(p, d, 0)
        self.assertEqual(p.feedback, Feedback(11, -1, 2))
        self.assertEqual(p.suffix, ((2,), (3,)))
        commit(p, d, 1)
        self.assertIsNone(p.feedback)
        d.action = (2,)
        commit(p, d, 0)
        self.assertIsNone(p.feedback)
        self.assertFalse(p.suffix)
        self.assertEqual(p.metrics["feedback_saved"], 1)

    def test_invalid_policy_does_not_survive_as_a_shorter_route(self):
        inc = FeedbackPassage()
        inc.fresh = [(1,)]
        env = SimpleNamespace(limit=3, steps=0, feat=lambda x: x)
        p = SimpleNamespace(
            feedback=Feedback(3),
            c=SimpleNamespace(depth=8),
            suffix=((2,), (1,)),
            metrics=Counter(),
            root_predictions={(1,): 1},
            guidance=SimpleNamespace(control=lambda x, h, side: (x + h,)),
            boundary=SimpleNamespace(env=env, state=lambda h: h, event=lambda h: -int(h == 2)),
            remaining_calls=lambda e: 8,
            tail_cap=112,
            window=SimpleNamespace(contains=lambda x: True),
        )
        inc.targets[1, (3,)] = 2
        self.assertFalse(inc.check_prefix(p))
        self.assertFalse(inc.previous(p))
        self.assertFalse(p.metrics["feedback_valid"])
        self.assertEqual(p.suffix, ((2,), (1,)))
        p.boundary.event = lambda h: int(h == 2)
        inc.fresh = [(1,)]
        self.assertTrue(inc.check_prefix(p))
        self.assertEqual(inc.previous(p), ((1,), (3,)))
        self.assertEqual(p.metrics["feedback_valid"], 1)

    def test_switch_requires_time_or_safety_and_endpoint_quality(self):
        g = SimpleNamespace(margin=lambda x: x)

        def trial(n, gap, margin=0.6):
            return Trial(0, n, "guide", path=[0] * n, state=margin, clearance=gap)

        old = trial(6, 0.3)
        self.assertIsNone(switch_reason(old, trial(5, 0.32), g))
        self.assertIsNone(switch_reason(old, trial(3, 0.22), g))
        self.assertIsNone(switch_reason(old, trial(3, 0.46, 0.3), g))
        self.assertEqual(switch_reason(old, trial(4, 0.31), g), "faster")
        self.assertEqual(switch_reason(old, trial(7, 0.46), g), "safer")
        old.source = "suffix"
        p = SimpleNamespace(
            guidance=g,
            metrics=Counter(),
            review_weight=0.1,
            layer_decay=0.98,
            feedback=Feedback(7),
        )
        report = {}
        inc = FeedbackPassage()
        best = inc.select_hit(p, [old, trial(5, 0.32)], lambda j: 0, report)
        self.assertIs(best, old)
        self.assertEqual(report["policy"], Feedback(7))
        self.assertEqual(p.metrics["blocked_switch"], 1)

    def test_coarse_only_compares_sampled_sides_and_excludes_failure(self):
        inc = FeedbackPassage()
        inc.lateral = (0, -1)
        p = SimpleNamespace(
            plan_root=0,
            metrics=Counter(),
            window=SimpleNamespace(project=lambda x, exp: (0,)),
            boundary=SimpleNamespace(point=lambda h: (0,)),
        )
        exp = (1,)
        order = [(1, 1), (1, -1), (0, 1), (0, -1)]
        self.assertEqual(inc.prioritize_faces(p, (0,), exp, order)[:2], order[-2:])
        self.assertEqual(inc.prioritize_faces(p, (1,), exp, order), order)
        rows = [
            face_row((0,), (-1,), 0, -1, [LIVE, None], 0.98),
            face_row((0,), (1,), 0, 1, [FAIL, FAIL], 0.98),
        ]
        with patch.object(RoutePassage, "sample_faces", return_value=rows):
            inc.checked = [(0, -1)]
            inc.sample_faces(p, (0,), exp, [])
            self.assertFalse(inc.support)
            inc.checked.append((0, 1))
            inc.sample_faces(p, (0,), exp, [])
            self.assertEqual(inc.support[exp], 0.5)
        inc.confirmed = True
        self.assertEqual(inc.prioritize_faces(p, (0,), exp, order), order)

    def test_actual_replanning_uses_new_root_and_obeys_budget(self):
        p = flight234.make(226107, Post(226107, "still"))
        env = p.boundary.env
        wind = env.wind.copy()
        env.begin()
        first = p.plan()
        self.assertIsNone(p.feedback)
        p.execute(first)
        self.assertIsNotNone(p.feedback)
        track = p.feedback
        env.begin()
        x = env.s.copy()
        before = p.metrics.copy()
        second = p.plan()
        stats = p.metrics - before
        self.assertIs(p.feedback, track)
        self.assertEqual(stats["feedback_attempts"], 1)
        self.assertEqual(stats["corrected"], 1)
        self.assertIn(track.action(p.guidance, x), p.root_predictions)
        self.assertEqual(
            env.calls - env.start_calls - env.steps,
            sum(stats[k + "_calls"] for k in ("fine", "continuous", "face", "review")),
        )
        self.assertLessEqual(stats["review_calls"] + stats["review_reused"], 112)
        self.assertTrue(second.credits)
        self.assertTrue(all(c.matrix.shape[1] == 15 for c in second.credits))
        self.assertEqual(p.window.origin, tuple(x))
        np.testing.assert_array_equal(env.s, x)
        np.testing.assert_array_equal(env.wind, wind)

    def test_reference_has_no_access_to_future_wind(self):
        env = Post(226107, "still")
        g = RouteGuidance(env)
        x = env.s.copy()
        plan = choose(env, g)
        self.assertLessEqual(env.calls, 48)
        env.resample_future(13572)
        self.assertEqual(choose(env, g), plan)
        self.assertEqual(env.steps, 0)
        np.testing.assert_array_equal(x, env.s)

    def test_changed_wind_only_affects_execution(self):
        normal = Offset(226107, "still")
        gust = Gust(226107, "still")
        np.testing.assert_equal(normal.s, gust.s)
        np.testing.assert_equal(normal.post, gust.post)
        np.testing.assert_equal(normal.wind * 3, gust.wind)
        u = (0.0,) * 4
        np.testing.assert_equal(normal.predict(normal.s, u), gust.predict(gust.s, u))
        normal.step(u)
        gust.step(u)
        np.testing.assert_equal(normal.s[:6], gust.s[:6])
        np.testing.assert_allclose(gust.s[6:9] - normal.s[6:9], normal.wind[0] * 2)
