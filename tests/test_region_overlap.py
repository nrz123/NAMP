"""Geometry, query caches, probability mass, and the live Flight203 planner."""

import unittest

import numpy as np
from test_matrix import dx, graph, planner, row

from experiments.flight197 import setup
from experiments.flight203 import Limited
from namp import AnchorRegion, RegionField
from namp.coordinates import FineFrame
from namp.diffusion import diffuse
from namp.graph import FAIL, GOAL, Model
from namp.mapped import MappedField
from namp.matrix import MatrixModel
from namp.regions import overlap_fraction
from scenarios.flight203 import Flight


class RegionalOverlap(unittest.TestCase):
    def test_anchor_between_two_centers(self):
        a = AnchorRegion((6.5,), (7.5,), 1)
        for cls in (RegionField, MappedField):
            f = cls(FineFrame((1,), (0,)), [a])
            f.start_queries()
            fine, coarse = f.view((0,)), f.view((1,))
            self.assertIsNone(fine.anchor((6,)))
            self.assertEqual(coarse.bounds((3,)), ((5,), (7,)))
            self.assertEqual(coarse.bounds((4,)), ((7,), (9,)))
            for k in (3, 4):
                self.assertEqual(coarse.anchor((k,)), 1)
                self.assertEqual(coarse.update_region((k,), -1, 0), 1)
                self.assertIsNone(fine.anchor((2 * k,)))
                self.assertIsNone(f.read((2 * k,)))
            self.assertEqual(f.revision, 0)
            self.assertEqual(fine.anchor((7,)), 1)
            self.assertEqual(f.read((6.5,)), 1)
            self.assertIsNone(f.read((7.5,)))
            legacy = cls(f.frame, [a], legacy_regions=True)
            self.assertIsNone(legacy.view((1,)).anchor((3,)))

    def test_partial_box_hits_absorb_original_mass(self):
        for model in (Model, MatrixModel):
            p = planner([AnchorRegion((0.72,), (0.81,), 1)])
            r = row({dx(1): 0.375, FAIL: 0.625})
            original = r.prob.copy()
            g = graph(p, model, [[r]])
            chain = diffuse(p, g)
            self.assertEqual(chain["events"], {GOAL: 0.375, FAIL: 0.625})
            self.assertEqual(chain["mass_error"], 0)
            self.assertEqual(r.prob, original)
            self.assertAlmostEqual(g.scores()[0, 0], -0.25 * 0.9)

    def test_denominator_is_source_volume(self):
        # Doubled resolution represents [5,7) and [6,7) exactly.
        self.assertEqual(overlap_fraction((12,), (4,), (13,), (2,)), 0.5)
        self.assertEqual(overlap_fraction((12,), (4,), (15,), (2,)), 0)
        self.assertEqual(overlap_fraction((0, 0), (4, 2), (0, 0), (2, 1)), 0.25)
        for cls in (RegionField, MappedField):
            f = cls(FineFrame((1,), (0,)))
            f.start_queries()
            coarse, fine = f.view((1,)), f.view((0,))
            points = [(i,) for i in range(12)]
            if cls is MappedField:
                fine.prepare(points)
            coarse.update_region((3,), 0.8, 0, 0.16)
            for _ in range(2):
                self.assertEqual(fine[6,], 0.4)
                self.assertEqual(fine.variances[6,], 0.04)
                self.assertEqual(fine[5,], 0.2)
                self.assertEqual(fine[7,], 0.2)
                self.assertNotIn((8,), fine)
                self.assertEqual(coarse[3,], 0.8)
                self.assertEqual(f.read((6,)), 0.8)
                if cls is MappedField:
                    self.assertEqual(fine.moments((6,), 1), (0.4, 0.04))
                    f.release_queries()
                    self.assertEqual(fine.gather(points)[5:8].tolist(), [0.2, 0.4, 0.2])
            self.assertEqual(f.revision, 1)
            self.assertAlmostEqual(fine.update_region((6,), 0.2, 0.5), 0.3)
            self.assertAlmostEqual(fine[6,], 0.3)
            self.assertAlmostEqual(coarse[3,], 0.3)
            coarse.update_region((4,), -0.4, 0)
            self.assertAlmostEqual(fine[7,], -0.1)
            coarse.update_region((3,), 0.6, 0)
            self.assertAlmostEqual(fine[7,], 0.15)
            self.assertEqual(f.read((7,)), -0.4)

    def test_mixed_scales_and_anchor_priority(self):
        f = MappedField(
            FineFrame((0.25, 2), (3, -5)), [AnchorRegion((2.6, -5.2), (2.7, -5.1), 1)]
        )
        # Disjoint anchors have no effect. A direct fixed hit has no inherited discount.
        f.start_queries()
        coarse = f.view((1, 1))
        coarse.update_region((0, 0), -0.8, 0)
        fine = f.view((0, 0))
        self.assertEqual(fine[(0, 0)], -0.4)
        self.assertEqual(fine[(-1, 0)], 1)
        self.assertEqual(fine[(1, 1)], -0.2)
        self.assertEqual(f.view((0, 2))[(0, 0)], -0.8)

    def test_flight_ball_with_batch_size_above_center_fast_path(self):
        e = Flight(2087401, "near")
        # Place a box face inside the goal sphere, while its center misses.
        center = np.zeros(12)
        center[:3] = e.goal
        center[0] += e.radius + 0.06
        self.assertEqual(e.event(center), 0)
        frame = FineFrame([0.1] * 12, center)
        f = MappedField(frame, anchor_at=e.region_anchor)
        f.start_queries()
        v = f.view((1,) + (0,) * 11)
        pts = [(k,) + (0,) * 11 for k in range(10)]
        # Only the first box intersects the ball. All other points are missing.
        # The nearest failure surface here is the tilt limit, 0.75 away.
        expected = [1] + [np.exp(-(0.06 + 0.2 * k)) - np.exp(-0.75) for k in range(1, 10)]
        np.testing.assert_allclose(v.gather(pts), expected, atol=1e-14)
        self.assertTrue(all(k not in v for k in pts[1:]))
        old = MappedField(frame, anchor_at=e.region_anchor, anchor_decay=None)
        old.start_queries()
        view = old.view((1,) + (0,) * 11)
        self.assertEqual(view.gather(pts).tolist(), [1] + [0] * 9)
        self.assertEqual(v.anchor(pts[0]), 1)
        self.assertIsNone(f.view((0,) * 12).anchor(pts[0]))
        self.assertIsNone(f.read(center))
        self.assertEqual(e.event(center), 0)
        self.assertEqual(e.steps, 0)

    def test_current_flight_entry_point(self):
        p = setup(Limited(2087401, "near"), legacy_regions=False)
        self.assertEqual(p.engine, "direct")
        self.assertIsNotNone(p.regions.anchor_box)
        self.assertFalse(p.regions.legacy_regions)
        e = p.boundary.env
        e.begin()
        d = p.plan()
        self.assertTrue(d.credits)
        self.assertGreater(p.regions.revision, 0)
        self.assertEqual(e.steps, 0)
        p.execute(d)
        self.assertEqual(e.steps, 1)

    def test_safe_center_with_unsafe_corners(self):
        e = Flight(2087402, "near")
        frame = FineFrame((0.1,) * 3 + (1.6,) + (0.1,) * 8, (0,) * 12)
        for strict, expected in [(False, None), (True, -1)]:
            f = MappedField(frame, anchor_at=e.region_anchor, negative_intersection=strict)
            self.assertEqual(f.view((0,) * 12).anchor((0,) * 12), expected)
            self.assertIsNone(f.read((0,) * 12))
            f = RegionField(
                FineFrame((1,), (0,)),
                [AnchorRegion((0.1,), (0.2,), -1)],
                negative_intersection=strict,
            )
            self.assertEqual(f.view((0,)).anchor((0,)), expected)
            self.assertEqual(f.read((0.15,)), -1)
