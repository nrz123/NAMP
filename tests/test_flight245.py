"""Frozen calibration, directed recovery and isolation checks."""

import csv
from pathlib import Path
from unittest import TestCase

import numpy as np

from benchmarks.flight238 import courses
from benchmarks.flight238_holdout import Exact
from benchmarks.flight244 import SEEDS as TRAIN
from benchmarks.flight244 import STRESS as PREVIOUS
from benchmarks.flight244_summary import validate_wind
from benchmarks.flight245 import ARMS, SEEDS, STRESS, cases
from benchmarks.flight245_backups import paired
from benchmarks.flight245_fit import train
from benchmarks.flight245_local import Switched, scores
from experiments.flight245 import make
from namp.recovery import POST, PRIOR, Tail, backup_index, pick, shortlist
from namp.recovery_review import RecoveryReview
from namp.timed_review import corrections
from scenarios.flight245 import RecoveryFlight


class RecoveryTests(TestCase):
    def test_isolation_and_matching(self):
        starts = set()
        train_seeds = set(TRAIN) | set(PREVIOUS)
        self.assertFalse((set(SEEDS) | set(STRESS)) & train_seeds)
        self.assertTrue(set(SEEDS).isdisjoint(STRESS))
        for i in range(8):
            for scene, _, seed, task, arms in cases(i):
                self.assertCountEqual(arms, ARMS)
                self.assertEqual((seed - 1) % 2, i % 2)
                self.assertNotIn((scene, seed, task), starts)
                starts.add((scene, seed, task))
                if seed in STRESS:
                    self.assertTrue(scene.startswith("gust"))
        self.assertEqual(len(starts), 512)

    def test_frozen_calibration(self):
        path = Path(__file__).resolve().parents[1] / "portability245" / "train.csv"
        with path.open() as fp:
            data = list(csv.DictReader(fp))
        self.assertTrue({int(r["seed"]) for r in data} <= set(TRAIN) | set(PREVIOUS))
        self.assertEqual(len(data), 463)
        a, b = train(data)
        np.testing.assert_allclose(a, PRIOR, rtol=0, atol=1e-8)
        np.testing.assert_allclose(b, POST, rtol=0, atol=1e-8)

    def test_no_access_to_execution_wind(self):
        env = dict(courses())["gust+1"](263105, "still")
        g = RecoveryFlight(env)
        g.observe(env.s, None)
        self.assertAlmostEqual(g.scale, 0.17)
        w = g.sequence(env.s, 16)
        np.testing.assert_array_equal(w[0], -w[1])
        self.assertTrue(np.all(np.linalg.norm(w[0, :3], axis=1) > 0))
        self.assertFalse(w[:, 3:].any())
        env.wind[:] = 100
        np.testing.assert_array_equal(w, g.sequence(env.s, 16))
        g.observe(env.s, env.s + 20)
        self.assertEqual(g.scale, 0.255)

    def test_lock_then_switch(self):
        env = dict(courses())["slot-1"](263103, "still")
        g = RecoveryFlight(env)
        f = list(corrections(10))[3]
        alt = list(corrections(9))[backup_index(3, 0, 10)]
        t = Tail(alt)
        with self.assertRaises(ValueError):
            t.action(g, env.s, 0)
        s = Switched(f, alt)
        self.assertEqual(s.action(g, env.s, 0), f.action(g, env.s))
        for i in range(1, 10):
            self.assertEqual(t.action(g, env.s, i), s.action(g, env.s, i))
        self.assertEqual(backup_index(0, 0, 10), 1)
        self.assertEqual(backup_index(0, 1, 10), 3)

    def test_backup_credit_and_routing(self):
        base = {2: 0.93, 0: 0.9}
        self.assertEqual(shortlist(base, {2: 0.85, 0: 0.90}), [2])
        self.assertEqual(shortlist(base, {2: 0.79, 0: 0.70}), [2, 0])
        self.assertEqual(shortlist(base, {2: 0.72, 0: 0.57}), [2])
        self.assertIsNone(pick({2: 0.48}, base))
        self.assertEqual(pick({2: 0.48 + 0.52 * 0.2}, base), 2)
        self.assertEqual(pick({2: 0.61, 0: 0.63}, base), 2)
        self.assertEqual(pick({2: 0.61, 0: 0.65}, base), 0)
        self.assertEqual(
            paired(np.array([-1, 1, 0, 1]), np.array([1, -1, 1, 1])),
            dict(original=2, switched=3, rescued=2, lost=1),
        )

    def test_calibration_brier_means_individual_losses(self):
        r = dict(
            arm="R245",
            scope="primary",
            used=1,
            raw=0.5,
            prior=0.5,
            probability=0.5,
            held=1,
            new_wins=8,
        )
        for out in scores([r]):
            self.assertAlmostEqual(out["brier"], 0.25)

    def test_planner_and_budgets(self):
        seed = 250103
        p = make(seed, dict(courses())["slot-1"](seed, "still"), "R245", Exact)
        env = p.boundary.env
        self.assertEqual((env.call_budget, env.cpu_budget, p.c.depth), (8000, 3.0, 24))
        self.assertIs(p.updates_factory, RecoveryReview)
        self.assertFalse(p.updates_factory.check_near)
        self.assertEqual(p.C.embed.in_features, 15)
        p.fine, p.coarse, p.span = [], [], 0.0
        env.begin()
        d = p.plan()
        self.assertTrue(d.passes and d.credits and p.coarse)
        self.assertGreater(p.metrics["appended_points"], 0)
        self.assertEqual(p.metrics["full"], 1)
        if "wind" in p.audit:
            validate_wind(p.audit["wind"], p.audit["timing"], 16, check_near=False)
