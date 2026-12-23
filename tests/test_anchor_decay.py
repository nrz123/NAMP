import unittest
from math import exp, hypot, inf, nan

import numpy as np

from experiments import flight222, flight_anchor
from experiments.flight_training import Frozen
from namp import AnchorDecay, AnchorRegion, RegionField, StateDomain
from namp.coordinates import FineFrame
from namp.mapped import MappedField
from namp.signed import Signed
from scenarios.flight203 import Flight


class AnchorDecayTests(unittest.TestCase):
    frame = FineFrame((1.0,), (0.0,))
    boxes = (
        AnchorRegion((2.0,), (3.0,), 0.6),
        AnchorRegion((-4.0,), (-3.0,), -0.8),
        AnchorRegion((4.0,), (5.0,), 1.0),
        AnchorRegion((-6.0,), (-5.0,), -1.0),
    )

    def test_nearest_by_sign_and_unassigned_until_first_write(self):
        for field in (RegionField, MappedField):
            f = field(self.frame, self.boxes, anchor_decay=AnchorDecay(2, 1))
            v = f.view((0,))
            k = (0,)
            expected = 0.6 * exp(-1) - 0.8 * exp(-3)
            self.assertAlmostEqual(v.get(k, 0.0), expected)
            self.assertAlmostEqual(f.view((1,)).get(k, 0.0), expected)
            self.assertNotIn(k, v)
            self.assertIsNone(v.lookup(k))
            self.assertIsNone(f.read((0.0,)))
            self.assertEqual(v.provenance(k), "missing")
            self.assertFalse(v.covered(k))
            self.assertEqual(f.revision, 0)
            self.assertEqual(v.variances.get(k, 0.25), 0.25)
            self.assertEqual(
                Signed("scalar").read(v, k, None), (0.6 * exp(-1), 0.8 * exp(-3), 0.0, 0.0)
            )
            if field is MappedField:
                self.assertEqual(v.moments(k, 0.25), (expected, 0.25))
                np.testing.assert_allclose(v.gather([k, (2,), k]), [expected, 0.6, expected])
            self.assertEqual(v.update_region(k, 0.0, 0.99), 0.0)
            self.assertIn(k, v)
            self.assertEqual(v.get(k), 0.0)
            self.assertEqual(v.update_region(k, 0.8, 0.5), 0.4)
            self.assertEqual(v.get(k), 0.4)
            self.assertEqual(v.update_region((2,), -1, 0), 0.6)
            self.assertEqual(v.get((-4,)), -0.8)
            self.assertEqual(f.revision, 2)

    def test_inherited_and_moving(self):
        f = MappedField(self.frame, self.boxes, moving=True)
        v = f.view((0,))
        self.assertAlmostEqual(v.get((0,)), 0.6 * exp(-2) - 0.8 * exp(-3))
        f.recenter(FineFrame((1.0,), (1.0,)))
        v = f.view((0,))
        self.assertAlmostEqual(v.get((0,)), 0.6 * exp(-1) - 0.8 * exp(-4))
        f.view((1,)).update_region((-1,), 0.8, 0)
        self.assertEqual(v.provenance((-2,)), "inherited")
        self.assertAlmostEqual(v.get((-2,)), 0.4)
        self.assertEqual(v.gather([(-2,)])[0], 0.4)

    def test_single_sign_periodic_and_legacy(self):
        f = RegionField(
            FineFrame((1.0,), (7.0,)),
            [AnchorRegion((0.25,), (1.0,), 1)],
            moving=True,
            domain=StateDomain(((0, 8),), periodic=(0,)),
        )
        self.assertAlmostEqual(f.view((0,)).get((0,)), exp(-1.25))
        self.assertEqual(
            RegionField(self.frame, self.boxes, anchor_decay=None).view((0,)).get((0,), 0.0),
            0.0,
        )
        self.assertEqual(RegionField(self.frame).view((0,)).get((0,), 0.0), 0.0)
        for x in (0, -1, inf, nan):
            with self.assertRaises(ValueError):
                AnchorDecay(negative=x)

    def test_flight_shapes(self):
        e = Flight(222201, "cross")
        for i, x, d in ((0, 4.9, 0.1), (2, 0.9, 0.1), (3, 0.7, 0.05), (5, -0.8, 0.2)):
            s = np.zeros(12)
            s[i] = x
            (dp, vp), (dn, vn) = e.anchor_distances(s)
            self.assertEqual((vp, vn), (1, -1))
            self.assertAlmostEqual(dn, d)
            self.assertAlmostEqual(dp, hypot(*(s[:3] - e.goal)) - e.radius)

    def test_current_full_planner_and_historical_replay(self):
        for arm in flight222.ARMS:
            p = flight_anchor.make(222201, "cross", arm)
            env = p.boundary.env
            env.begin()
            before = env.calls
            p._center_chart()
            v = p.regions.view(p.fine_exp)
            k = (0,) * 12
            x = v.physical_center(k)
            expected = sum(val * exp(-d) for d, val in env.anchor_distances(x))
            self.assertNotEqual(expected, 0)
            self.assertAlmostEqual(v.get(k, 0.0), expected)
            self.assertEqual(env.calls, before)
            self.assertEqual(p.regions.revision, 0)
            d = p.plan()
            self.assertAlmostEqual(d.passes[0]["before"], expected)
            self.assertGreaterEqual(len(d.passes), 3)
            self.assertGreater(p.regions.revision, 0)
            self.assertIsNone(flight222.make(222201, "cross", arm, Frozen).regions.anchor_decay)
