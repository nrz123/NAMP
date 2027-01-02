"""Conditional graph laws, fallback timing, warm planner interfaces and pairing."""

from collections import Counter
from unittest import TestCase

import numpy as np

from benchmarks.flight246 import Measured
from benchmarks.flight250 import cases as previous
from benchmarks.flight251 import ARMS, SCOPES, cases, designs
from experiments.flight251 import make
from namp.graph import event_of
from namp.reserve import alternatives, choose, trigger
from scenarios.flight251 import ChanceFlight


class Flight251Test(TestCase):
    def test_strata(self):
        old = {s for i in range(8) for _, _, s, _, _ in previous(i)}
        counts = Counter()
        keys = set()
        for shard in range(8):
            for name, _, s, t, arms in cases(shard):
                self.assertEqual((s - 1) % 2, shard % 2)
                self.assertCountEqual(arms, ARMS)
                self.assertNotIn(s, old)
                self.assertNotIn((name, s, t), keys)
                keys.add((name, s, t))
                counts[next(k for k, ids in SCOPES if s in ids)] += 1
        self.assertEqual(
            counts,
            dict(persistent=256, replication=192, independent=128, transfer=128, distant=128),
        )

    def test_conditional_moments(self):
        env = dict(designs())["ar-1"](282101, "forward")
        g = ChanceFlight(env)
        x = env.s.copy()
        y = x.copy()
        y[6:9] += [0.2, 0.3, 0.1]
        g.observe(x, None)
        for _ in range(2):
            g.observe(y, x)
        kicks, w = g.quadrature()
        self.assertGreater(g.rho, 0)
        self.assertEqual(len(kicks), 7)
        self.assertEqual(sum(w), 1)
        mean = w @ kicks
        np.testing.assert_allclose(mean, g.rho * (y[6:9] - x[6:9]))
        covariance = (kicks - mean).T @ (np.array(w)[:, None] * (kicks - mean))
        np.testing.assert_allclose(
            covariance, g.scale**2 * (1 - g.rho**2) * np.diag([1, 1, 1 / 1.7**2]), atol=1.0e-14
        )
        env.resample_future(987)
        np.testing.assert_array_equal(kicks, g.quadrature()[0])
        for late in (False, True):
            draws = g.paired_wind(x, 8, late)
            np.testing.assert_allclose(
                draws.mean(0), g.rho ** np.arange(8)[:, None] * mean, atol=1.0e-14
            )

    def test_deadline_and_room(self):
        rows = [[0.4, 8, 0.35, 0.3, [1]], [0.2, 6, 0.1, 0.6, [0]]]
        self.assertEqual(trigger(rows, [0, 1], False, 8), "deadline")
        self.assertEqual(trigger(rows, [1, 0], False, 8), "clearance")
        self.assertIsNone(trigger(rows, [1], True, 8))
        self.assertIsNone(trigger(rows, [], False, 8))
        for left in range(3, 17):
            opts = list(alternatives(left, 1.9, 0.8))
            self.assertTrue(all(f.remaining == left and abs(f.lateral[0]) <= 2 for f in opts))

    def test_backup_weight_and_rejection(self):
        rows = [[0.2, 8, 0.07, 0.5, [1]], [0.1, 7, 0.1, 0.5, [0]]]
        bad = ([-1, 0], [-0.2, 0.1])
        safe = ([1, 1], [0.3, 0.3])
        self.assertEqual(choose(rows, [0, 1], [bad, bad], None), -1)
        self.assertEqual(choose(rows, [0, 1], [bad, bad], [bad, safe]), 1)
        self.assertEqual(choose(rows, [0, 1], [safe, bad], [bad, safe]), 0)

    def test_root_distribution_is_separate_from_nominal_ledger(self):
        seed = 282101
        env = dict(designs())["ar-1"](seed, "forward")
        p = make(seed, env, "R251", Measured)
        p.fine, p.coarse, p.span, p.span2 = [], [], 0.0, 0.0
        update = p.updates_factory()
        p.updates_factory = lambda: update
        env.begin()
        d = p.plan()
        self.assertEqual((env.call_budget, env.cpu_budget, p.c.depth), (8000, 3.0, 24))
        self.assertGreaterEqual(len(d.passes), 3)
        self.assertEqual(len(d.credits), sum(map(len, p.audit["discovery"]["levels"])))
        self.assertTrue(all(c.matrix.shape[1] == 15 for c in d.credits))
        self.assertGreater(p.audit["innovation"]["split"], 0)
        self.assertEqual(env.calls, 57 + p.metrics["oracle_samples"])
        self.assertEqual(env.steps, 0)
        for a, row in update.conditional.items():
            raw = p.row_cache[p.plan_root, a]
            self.assertEqual(len(raw.prob), 1)
            self.assertEqual(update.targets[p.plan_root, a], p.root_predictions[a])
            self.assertAlmostEqual(sum(row.prob.values()), 1)
            self.assertAlmostEqual(sum(row.raw.values()), 1)
            self.assertEqual(row.samples, 1)
            for k, prob in row.prob.items():
                if event_of(k[0]) is None:
                    self.assertAlmostEqual(sum(row.front[k].values()), prob)
        nominal = p.boundary.state(p.root_predictions[d.action]).copy()
        p.execute(d)
        np.testing.assert_array_equal(p.expected, nominal)
        np.testing.assert_allclose(env.s[6:9] - nominal[6:9], env.wind[0], atol=1e-14)

    def test_forecast_reference_uses_each_kick_once(self):
        from benchmarks.flight251_cem import ConditionalWorld
        from scenarios.flight_guidance import LocalClearance

        env = dict(designs())["ar-1"](282101, "forward")
        g = ChanceFlight(env)
        g.endpoints = {}
        x = env.s.copy()
        y = x.copy()
        y[6:9] += [0.2, 0.3, 0.1]
        g.observe(x, None)
        g.observe(y, x)
        self.assertEqual(g.rho, 0)
        g.observe(y, x)
        self.assertGreater(g.rho, 0)
        u = g.control(x, 14)
        plain = LocalClearance(env)
        self.assertEqual(u, plain.control(x, 14))
        self.assertEqual(g.clearance(x), plain.clearance(x))
        z = ConditionalWorld(env, g)
        env.begin()
        a = np.array([x])
        for i in range(1, 4):
            nominal = env.predict_many(a, [u])
            if i == 1:
                first = nominal[0].copy()
            a = z.predict_many(a, [u])
            np.testing.assert_array_equal(g.endpoints[u], first)
            nominal[:, 6:9] += g.rho**i * g.previous
            np.testing.assert_allclose(a, nominal, atol=1e-14)
