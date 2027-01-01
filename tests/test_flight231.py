"""Check the units at interfaces, in risk backup and in a complete planner."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from experiments import flight226, flight231
from namp.clock import TICKS, ClockPassage, distribution, opportunity, tick
from namp.entry import exits
from namp.graph import DEAD, GOAL, discounted_coefficients, move
from namp.interface import LIVE, face_row
from namp.soft_policy import combine
from namp.uncertainty import variance

BETA = 0.97 ** (1 / TICKS)


class ClockTests(TestCase):
    def test_two_boxes_one_action(self):
        path = np.linspace(-0.25, 2.75, 7).reshape(1, 7, 1)
        intervals = []
        for x in (0, 1):
            trace = []
            status = exits(path, np.zeros((1, 6)), (x,), (x + 1,), (0,), (8,), timing=trace)
            self.assertEqual(status, ({(0, 1)}, False))
            _, begin, end, _ = trace[0]
            intervals.append((tick(begin, 6), tick(end, 6)))
        self.assertEqual(intervals, [(8, 40), (40, 72)])
        duration = intervals[0][0] + sum(b - a for a, b in intervals)
        self.assertAlmostEqual(BETA**duration, 0.97 ** (72 / 96))

    def test_unknown_stop_or_corner_provides_no_time(self):
        for end, stop in [([1.5, 1.5], 0), ([1.5, 0.5], -1)]:
            timing = []
            _, unknown = exits(
                np.array([[[0.5, 0.5], end]]),
                np.array([[stop]]),
                (0, 0),
                (1, 1),
                (0, 0),
                (8, 8),
                timing=timing,
            )
            self.assertTrue(unknown)
            self.assertEqual(timing, [])

    def test_missing_time_and_marginals(self):
        base = face_row((0,), (1,), 0, 1, [LIVE, None], 0.97)
        live = move((0,), (1,))
        row = distribution(base, BETA, [(0.5, [24, 144])])
        self.assertEqual(
            row.prob,
            {(live, 24): 0.125, (live, 144): 0.125, (live, TICKS): 0.25, (DEAD, TICKS): 0.5},
        )
        expected = 0.125 * (BETA**24 + BETA**144) + 0.25 * 0.97
        self.assertAlmostEqual(row.coefficient[live], expected)
        other = distribution(face_row((0,), (1,), 0, 1, [GOAL], 0.97), BETA, [(1, [3])])
        self.assertEqual(set(t for _, t in other.prob), {TICKS})
        mixed = combine([row, other], np.array([0.4, 0.6]), BETA)
        self.assertAlmostEqual(mixed.coefficient[live], 0.4 * expected)
        for obs in [[(1, [0])], [(0.9, [2]), (0.2, [12])]]:
            with self.assertRaises(ValueError):
                distribution(base, BETA, obs)

    def test_risk_uses_second_moment_of_discount(self):
        base = face_row((0,), (1,), 0, 1, [LIVE], 0.97)
        row = distribution(base, BETA, [(1, [24, 144])])
        graph = SimpleNamespace(
            rows=[[row]],
            dead=lambda i: False,
            resolve=lambda i, lab: ("unknown", (1,)),
            store={(1,): 1.0},
            variance={(1,): 0.0},
        )
        self.assertAlmostEqual(
            variance(graph, 0, 0, SimpleNamespace(unknown_std=0.06), BETA),
            (BETA**24 - BETA**144) ** 2 / 4,
        )

    def test_continuation_and_route_cache(self):
        env = SimpleNamespace(
            limit=2, steps=0, path_events=lambda p: np.zeros(p.shape[:-1], int)
        )

        def fetch(states, controls, stats):
            stats["face_calls"] += 1
            return np.array([0.45, 0.55, 0.65, 0.75, 0.91, 1.08]).reshape(1, 1, 6, 1)

        view = SimpleNamespace(bounds=lambda point: ((0.0,), (1.0,)))
        planner = SimpleNamespace(
            boundary=SimpleNamespace(env=env),
            clock_cap=1,
            actions=[(0.0,)],
            paths=SimpleNamespace(fetch=fetch),
            metrics=Counter(),
            regions=SimpleNamespace(view=lambda exp: view),
            window=SimpleNamespace(origin=(0,), rules=SimpleNamespace(radii=(8,))),
        )
        update = ClockPassage()
        update.allowance = lambda p: 2
        key = ((-1,), (0,), (1,))
        update.sources[key] = ((3,),)
        update.probes[(3,)] = (np.linspace(-0.25, 0.35, 7).reshape(1, 7, 1), np.zeros((1, 6)))
        routes = update.routes_from(planner, *key)
        self.assertGreater(routes[0][0][(0, 1)][0], TICKS)
        self.assertTrue(routes[0][1])
        self.assertIs(routes, update.routes_from(planner, *key))
        self.assertIsNone(update.extend(planner, None, None))
        planner.clock_cap = 2
        env.steps = 1
        self.assertIsNone(update.extend(planner, None, None))
        self.assertEqual(planner.metrics["clock_calls"], 1)
        self.assertEqual(planner.metrics["long_passages"], 1)

    def test_peak_requires_observed_progress(self):
        self.assertEqual(opportunity([-3, -2, -2.5, -2.1], -0.1), (-2.2, 2))
        for values in [[-2, -3, -4], [-1, -3, -2, -4], [-1], [-3, -2, -1]]:
            self.assertEqual(opportunity(values, -0.1)[1], len(values))

    def test_plan_preserves_fine_clock_and_budget(self):
        p = flight231.make(226107, "still", budget=flight226.Budget(depth=4))
        env = p.boundary.env
        env.begin()
        x, w = env.s.copy(), env.wind.copy()
        d = p.plan()
        self.assertGreater(p.metrics["clock_rows"], 0)
        self.assertLessEqual(p.metrics["clock_calls"], p.metrics["clock_extensions"])
        self.assertLessEqual(p.metrics["clock_extensions"], 12)
        self.assertEqual(
            env.calls,
            57 + sum(p.metrics[f + "_calls"] for f in ("face", "fine", "continuous", "review")),
        )
        for g, _ in p.chain_cache:
            if g.source_exp is not None:
                self.assertAlmostEqual(g.tick_decay**TICKS, p.layer_decay)
            else:
                self.assertAlmostEqual(g.decay, p.layer_decay)
            for rows in g.rows:
                for r in rows:
                    self.assertAlmostEqual(sum(r.prob.values()), 1)
                    self.assertTrue(all(t >= 1 and int(t) == t for _, t in r.prob))
                    self.assertEqual(r.coefficient, discounted_coefficients(r.prob, g.decay))
        np.testing.assert_array_equal(env.s, x)
        np.testing.assert_array_equal(env.wind, w)
        p.execute(d)
        self.assertEqual(env.steps, 1)
