"""Joint response fitting can suggest a control, never certify an unmeasured hit."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from experiments import flight226, flight232
from namp.intercept import correction
from namp.progress import review


class InterceptTests(TestCase):
    def test_only_complete_pairs_contribute(self):
        points = {
            (0, 0): [1.0, 2.0],
            (1, 0): [2.0, 2.0],
            (-1, 0): [0.0, 2.0],
            (0, 1): [0.0, 4.0],
        }
        self.assertEqual(correction(points, np.array, 1.0), (-0.5, 0.0))
        with self.assertRaises(ValueError):
            correction(points, np.array, 0.0)
        points.pop((0, 0))
        self.assertIsNone(correction(points, np.array, 1.0))

    def test_bounded_joint_correction(self):
        points = {
            (0, 0): [1, 8],
            (1, 0): [2, 9],
            (-1, 0): [0, 7],
            (0, 1): [2, 7],
            (0, -1): [0, 9],
        }
        self.assertEqual(correction(points, np.array, 0.05), (-1.0, 1.0))

    def test_margin_only_breaks_ties_at_same_hit_time(self):
        actions = [(0.0,), (1.0,)]
        rows = [SimpleNamespace(action=a, stopped=False) for a in actions]
        graph = SimpleNamespace(root=0, rows=[rows])
        env = SimpleNamespace(
            limit=2, steps=0, feat=lambda x: x, event=lambda x: int(x[0] >= 3)
        )
        sim = SimpleNamespace(env=env, event=lambda h: 0, state=lambda h: np.array([h], float))
        p = SimpleNamespace(
            actions=actions,
            partial_controls=(),
            fit_controls=(),
            boundary=sim,
            metrics=Counter(),
            c=SimpleNamespace(depth=24),
            review_horizon=5,
            review_weight=0.06,
            plan_root=0,
            root_predictions={actions[0]: 1, actions[1]: 2},
            increment=SimpleNamespace(targets={}),
            row_cache={},
            layer_decay=0.9,
            window=SimpleNamespace(contains=lambda state: True),
            remaining_calls=lambda env: 0,
            pilot_cache={(2, actions[0]): np.array([3.01]), (2, actions[1]): np.array([3.1])},
            goal_margin=lambda state: state[0] - 3,
        )
        choice, report = review(p, graph, [1.0, 0.0], 0)
        self.assertEqual(choice, 1)
        self.assertEqual(report["calls"], 0)
        self.assertEqual(p.metrics["margin_changes"], 1)
        self.assertEqual(p.metrics["pilot_replayed"], 2)
        sim.event = lambda h: int(h == 1)
        self.assertEqual(review(p, graph, [1.0, 0.0], 0)[0], 0)

    def test_full_planner_billing_isolation_and_horizon(self):
        p = flight232.make(226107, "reverse", budget=flight226.Budget(depth=4))
        env = p.boundary.env
        env.begin()
        x, w = env.s.copy(), env.wind.copy()
        d = p.plan()
        self.assertEqual(len(set(p.partial_controls)), 10)
        self.assertLessEqual(len(p.fit_controls), 3)
        self.assertGreater(p.metrics["fit_controls"], 0)
        self.assertTrue(
            all(a in p.root_predictions and max(map(abs, a)) <= 1 for a in p.fit_controls)
        )
        self.assertGreater(p.metrics["pilot_replayed"], 0)
        self.assertLessEqual(p.metrics["pilot_replayed"], p.metrics["pilot_calls"])
        self.assertLessEqual(p.metrics["pilot_calls"], p.metrics["review_calls"])
        self.assertLessEqual(p.metrics["review_calls"] + p.metrics["review_reused"], 28 * 3)
        self.assertEqual(
            env.calls,
            57 + sum(p.metrics[f + "_calls"] for f in ("face", "fine", "continuous", "review")),
        )
        np.testing.assert_array_equal(env.s, x)
        np.testing.assert_array_equal(env.wind, w)
        self.assertEqual(p.metrics["oracle_samples"], env.calls - 57)
        p.execute(d)
        env.begin()
        env.limit = env.steps + 1
        p.plan()
        self.assertEqual(p.pilot_cache, {})
        self.assertEqual(p.fit_controls, ())
        self.assertEqual(p.partial_controls, p.fixed_controls)

    def test_guarded_radius_and_clock(self):
        points = {
            (0, 0): [1, 8],
            (1, 0): [2, 9],
            (-1, 0): [0, 7],
            (0, 1): [2, 7],
            (0, -1): [0, 9],
        }
        proposal = correction(points, np.array, 0.45, bound=1.0)
        self.assertAlmostEqual(np.linalg.norm(proposal), 1, places=6)
        self.assertLess(proposal[0], 0)
        self.assertGreater(proposal[1], 0)
        with self.assertRaises(ValueError):
            correction(points, np.array, 0.45, bound=-1)
        p = flight232.make(226107, "still", guarded=True, budget=flight226.Budget(depth=4))
        env = p.boundary.env
        env.begin()
        d = p.plan()
        self.assertFalse(hasattr(p, "rank_path"))
        self.assertFalse(hasattr(p, "review_safety_power"))
        self.assertEqual(p.metrics["clock_calls"], 0)
        self.assertEqual(p.metrics["clock_rows"], 0)
        self.assertGreater(p.metrics["fit_controls"], 0)
        self.assertTrue(all(np.linalg.norm(a) < 1 + 1e-6 for a in p.fit_controls))
        self.assertEqual(
            env.calls,
            57 + sum(p.metrics[f + "_calls"] for f in ("face", "fine", "continuous", "review")),
        )
        p.execute(d)
