"""Sparse flight, diagnostic specificity and transfer integrity."""

import unittest
from types import SimpleNamespace

import numpy as np

from experiments.flight197 import CONFIG, DISTANCES, ROOT, TEST, TRAIN, Flight, Limited, setup
from experiments.flight197_run import checkpoint, flags, measure, neutralize
from experiments.hover180 import Hover, read, snapshot
from namp.coordinates import FineFrame
from namp.feedback import fork
from namp.mapped import MappedField
from namp.training import _identity, _restore


class FlightTest(unittest.TestCase):
    def test_distance_pairs_and_physics(self):
        for c in TEST:
            env = [Flight(c, d) for d in DISTANCES]
            old = Hover(c)
            for x in env:
                np.testing.assert_array_equal(x.s, env[0].s)
                np.testing.assert_array_equal(x.wind, old.wind)
                self.assertAlmostEqual(np.linalg.norm(x.goal - x.s[:3]), x.distance)
                self.assertEqual(x.event(x.s), 0)
                self.assertEqual(
                    x.transition(x.s, x.actions[5]), old.transition(x.s, x.actions[5])
                )
                self.assertEqual(x.waypoint_reward(x.s), 0.0)
                self.assertEqual(x.score(x.s), 0.0)
                self.assertIsNone(x.region_anchor(x.s))

    def test_terminal_safety_priority(self):
        e = Flight(TEST.start, 3.6)
        center = np.zeros(12)
        center[:3] = e.goal
        failed = center.copy()
        failed[3] = 0.75
        out = center.copy()
        out[2] = e.radius + 0.000001
        self.assertEqual(e.region_anchor_many(np.array([center, failed, out])), [1, -1, None])
        self.assertEqual(e.score(out), 0.0)
        self.assertEqual(e.score(failed), -1.0)
        self.assertEqual(e.score(center), 1.0)

    def test_only_coarse_positive_returns_are_neutralized(self):
        chart = FineFrame([1.0], [0.0])
        field = MappedField(
            chart, anchor_at=lambda x: 1.0 if x[0] > 0 else -1.0 if x[0] < 0 else None
        )
        coarse = field.view([1])
        fine = field.view([0])
        with neutralize(SimpleNamespace(regions=field)):
            self.assertEqual(coarse.anchor((1,)), 0)
            self.assertEqual(coarse.get((1,)), 0)
            self.assertEqual(coarse.anchor((-1,)), -1)
            self.assertIsNone(coarse.anchor((0,)))
            self.assertEqual(fine.get((2,)), 1)
        field.release_queries()
        self.assertEqual(coarse.anchor((1,)), 1)

    def test_strict_excludes_existing_evidence_and_root(self):
        miss = [0, False, 4, False]
        root = [1, True, 1, False]
        contact = [0.01, False, 8, True]
        z = dict(contacts=[[miss, contact]], exact=False, centers=False)
        self.assertTrue(flags(z)["strict"])
        for key in ["exact", "centers"]:
            self.assertFalse(flags(dict(z, **{key: True}))["strict"])
        for other in [[contact, miss], [miss, root]]:
            self.assertFalse(flags(dict(z, contacts=z["contacts"] + [other]))["strict"])

    def test_both_original_banks_preserved(self):
        for group in TRAIN:
            self.assertFalse(set(TRAIN[group]) & set(TEST))
            first = read(ROOT / group / "imported.json.gz")
            original = read(snapshot(group))
            self.assertEqual({**original, "identity": first["identity"]}, first)
            new = read(ROOT / group / "learned.json.gz")
            self.assertGreater(new["updates"], original["updates"])
            self.assertEqual(new["branch"] - original["branch"], len(TRAIN[group]))

    def test_recorded_positive_changes_action(self):
        # A recorded mid-range case for regression testing, never a training seed.
        seed = 197245
        p = setup(Limited(seed, 2.4))
        _restore(p, checkpoint(ROOT, seed, "post"), _identity(p))
        p.branch += 1
        other = fork(p)
        d, r = measure(p, "post")
        alt, s = measure(other, "post", mask=True)
        self.assertEqual(p.c, CONFIG)
        self.assertTrue(flags(r)["strict"])
        self.assertFalse(flags(s)["coarse"])
        self.assertGreater(r["v"][-1], s["v"][-1])
        self.assertFalse(np.allclose(d.action, alt.action))
        self.assertEqual(other.boundary.env.steps, 0)
        self.assertEqual(p.boundary.env.steps, 0)
