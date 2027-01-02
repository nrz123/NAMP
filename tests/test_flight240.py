"""Numerical and budget invariants for the locked-target and wind comparisons."""

import json
from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from benchmarks.flight238 import courses
from benchmarks.flight240 import ARMS, SEEDS, STRESS, cases, trace
from namp.distant_routes import destination, stress
from namp.domain import Box
from namp.group_values import Pair
from scenarios.flight240 import DistantFlight


def box(x):
    return Box((x, -0.1, -0.1), (x + 0.2, 0.1, 0.1), (x + 0.1, 0.0, 0.0), 0.008, (2, 1, 1))


class DistantTests(TestCase):
    def test_lock_uses_near_face_and_current_velocity(self):
        g = DistantFlight(dict(courses())["slot-1"](251104, "forward"))
        g.goal = (3.6, 0.0, 0.0)
        x = np.zeros(12)
        items = [box(a) for a in (-1, 0.55, 0.61, 1.3, 4)]
        self.assertEqual([b for b, _, _ in g.forward(x, items)], items[2:4])
        x[6] = 3.0
        self.assertEqual([b for b, _, _ in g.forward(x, items)], items[3:4])
        g.goal = (-3.6, 0.0, 0.0)
        x[6] = 0
        self.assertAlmostEqual(g.forward(x, items)[0][1], 0.8)

    def test_risk_can_change_the_preselected_box(self):
        a, b = box(0.7), box(1.0)
        data = [(a, 0.7, 0.7), (b, 1.0, 1.0)]
        bank = {a: Pair(0, 0.4), b: Pair(0, 0.4, 1)}
        self.assertIs(destination(data, bank, False, 0.45)[0], b)
        self.assertIs(destination(data, bank, True, 0.45)[0], a)
        self.assertIsNone(destination([], bank, True, 0.45))

    def test_noise_is_paired_and_the_same_for_shorter_horizons(self):
        a = DistantFlight.shocks(4, 8)
        np.testing.assert_array_equal(a[:2], -a[2:])
        np.testing.assert_array_equal(a[:, :5], DistantFlight.shocks(4, 5))
        self.assertFalse(np.array_equal(a, DistantFlight.shocks(3, 8)))

    def test_identical_route_noise_and_budget_guard(self):
        env = dict(courses())["gust-1"](251104, "forward")
        g = DistantFlight(env)
        state = env.s.copy()
        wind = env.wind.copy()
        u = g.control(state, 16)
        nxt = env.predict(state, u)
        p = SimpleNamespace(
            guidance=g,
            boundary=SimpleNamespace(env=env, state=lambda _: nxt),
            metrics=Counter(),
            remaining_calls=lambda _: 15,
            root_predictions={u: 1},
        )
        t = SimpleNamespace(path=[u] * 3)
        opts = [(t, None)] * 2
        before = env.calls
        self.assertIsNone(stress(p, opts))
        self.assertEqual(before, env.calls)
        p.remaining_calls = lambda _: 16
        data = stress(p, opts)
        self.assertEqual(data["choice"], 0)
        self.assertEqual(data["scores"][0], data["scores"][1])
        self.assertEqual(data["calls"], env.calls - before)
        self.assertEqual(p.metrics["repair_calls"], 16)
        np.testing.assert_array_equal(env.s, state)
        np.testing.assert_array_equal(env.wind, wind)
        np.testing.assert_array_equal(nxt, env.predict(state, u))

    def test_target_touch_after_prefix(self):
        b = box(0.7)
        path = [(0, 0, 0), (0.5, 0, 0), (0.71, 0, 0)]
        pool = ([1, 2], [[3]], [])
        d, t = trace(dict(pool=pool, routes=[(0, False, b, path, (0,))]))
        self.assertEqual(json.loads(t)["routes"][0][3:5], [3, 3])
        self.assertEqual(d, trace(dict(pool=pool, routes=[]))[0])

    def test_design_balances_streams(self):
        keys = []
        for i in range(8):
            for name, _, s, task, order in cases(i):
                self.assertEqual(s % 2, (i + 1) % 2)
                self.assertEqual(sorted(order), sorted(ARMS))
                keys.append((name, s, task))
        self.assertFalse(set(SEEDS) & set(STRESS))
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(keys), 320)
