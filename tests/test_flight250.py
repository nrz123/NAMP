"""Drift timing, delayed expansion and held-out pairing."""

from collections import Counter
from unittest import TestCase

import numpy as np

from benchmarks.flight246 import Measured
from benchmarks.flight249 import cases as previous
from benchmarks.flight250 import ARMS, SCOPES, cases, designs
from experiments.flight250 import make
from namp.risk_discovery import horizon
from scenarios.flight248 import PassageFlight
from scenarios.flight250 import DriftFlight


class Flight250Test(TestCase):
    def test_strata(self):
        old = {s for i in range(8) for _, _, s, _, _ in previous(i)}
        counts = Counter()
        keys = set()
        for shard in range(8):
            for name, _, s, task, order in cases(shard):
                self.assertEqual((s - 1) % 2, shard % 2)
                self.assertNotIn(s, old)
                self.assertCountEqual(order, ARMS)
                key = name, s, task
                self.assertNotIn(key, keys)
                keys.add(key)
                counts[next(group for group, seeds in SCOPES if s in seeds)] += 1
        self.assertEqual(
            counts,
            dict(persistent=192, replication=128, independent=128, transfer=128, distant=128),
        )

    def test_physical_distance_and_geometry(self):
        envs = dict(designs())
        for name in ("far_gate", "far_weave"):
            for seed in range(250101, 250109):
                env = envs[name](seed, "still")
                g = DriftFlight(env)
                d, spread = g.geometry(env.s)
                self.assertEqual(d, 4.5)
                self.assertGreater(spread, 0.65)
                self.assertEqual(env.event(env.s), 0)
                final = env.s.copy()
                final[:3] = env.goal
                self.assertEqual(env.event(final), 1)
                np.testing.assert_array_equal(env.wind, envs["offset"](seed, "still").wind)

    def test_drift_is_causal_and_does_not_double_count_the_last_impulse(self):
        env = dict(designs())["ar-1"](250111, "forward")
        g, old = DriftFlight(env), PassageFlight(env)
        x = env.s.copy()
        v = np.array([0.0, 0.4, 0.0])
        y = x.copy()
        y[6:9] += v
        for model in (g, old):
            model.observe(x, None)
            model.observe(y, x)
        np.testing.assert_array_equal(g.sequence(x, 5), old.sequence(x, 5))
        self.assertEqual(g.section(x, 5), old.section(x, 5))
        for model in (g, old):
            model.observe(y, x)
        self.assertAlmostEqual(g.rho, 0.16 / 0.36)
        self.assertEqual(g.lateral_offset(1, 0, g.dt), 0)
        self.assertAlmostEqual(g.lateral_offset(1, 0, 2 * g.dt), g.dt * g.rho * 0.4)
        w = g.sequence(x, 6)
        np.testing.assert_allclose(w.mean(axis=0), g.rho ** np.arange(1, 7)[:, None] * v)
        np.testing.assert_allclose(w[0] - w[1], 2 * old.sequence(x, 6)[0])
        env.resample_future(20)
        np.testing.assert_array_equal(w, g.sequence(x, 6))
        g.observe(y, None)
        self.assertEqual(g.rho, 0)

    def test_original_fine_cap_and_unresolved_search(self):
        for base in (None, (1, 2, 1), (1, 3, 3)):
            self.assertEqual(horizon(base, 4.5, 0.9, 0.0, 0), (3, base[1], 8) if base else None)
        self.assertEqual(horizon((1, 2, 1), 3.6, 0.1, 0.2, 0), (1, 2, 1))
        self.assertEqual(horizon((1, 2, 1), 3.6, 0.1, 0.4, 0), (2, 2, 6))

    def test_joint_planner_identical_first_two_sweeps(self):
        logs = []
        for arm in ("R250L", "R250"):
            seed = 250123
            env = dict(designs())["far_gate"](seed, "still")
            p = make(seed, env, arm, Measured)
            self.assertEqual((env.call_budget, env.cpu_budget, p.c.depth), (8000, 3.0, 24))
            p.fine, p.coarse, p.span, p.span2 = [], [], 0.0, 0.0
            env.begin()
            d = p.plan()
            z = p.audit["discovery"]
            self.assertEqual(z["levels"], [r["nodes"][1:] for r in d.passes])
            self.assertEqual(len(d.credits), sum(map(len, z["levels"])))
            self.assertTrue(all(c.matrix.shape[1] == 15 for c in d.credits))
            self.assertEqual(env.calls, 57 + p.metrics["oracle_samples"])
            self.assertEqual(env.steps, 0)
            logs.append(z)
        a, b = logs
        self.assertEqual(a["hits"], b["hits"])
        self.assertEqual(a["levels"][:2], b["levels"][:2])
        self.assertEqual(a["limits"], a["final"])
        self.assertNotEqual(a["final"], b["final"])
        self.assertGreater(sum(b["levels"][2]), sum(a["levels"][2]))
