"""Finite charts, safety volume, candidate masks, projection and closed-loop entry."""

import math
import unittest
from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import numpy as np
from scipy.integrate import quad

from experiments.flight209 import TEST, make, tasks
from namp import AnchorRegion, RegionField, RegionPlanner, StateDomain
from namp.abstraction import Projection
from namp.attention import output_heads
from namp.coordinates import FineFrame
from namp.domain import Grid, disk_area
from namp.graph import DEAD, FAIL, LawRow, LawView
from namp.mapped import MappedField
from namp.matrix import MatrixProjection
from namp.search import candidates
from scenarios.flight203 import TASKS


class DomainTests(unittest.TestCase):
    def test_saturated_under_shift_and_remaining_axis(self):
        frame = FineFrame((0.4, 0.1), (0.31, -1.7))
        d = StateDomain(((-1, 1), None))
        g = Grid(frame, d)
        self.assertEqual(g.axes, {0: 3})
        self.assertEqual(g.ranges((3, 1)), {0: (0, 0)})
        for k in (-8, 0, 9):
            b = g.box((k * 8, 0), (8, 1))
            self.assertEqual((b.lo[0], b.mid[0], b.hi[0]), (-1, 0, 1))
        p = SimpleNamespace(
            scale_limits=g.caps(5),
            c=SimpleNamespace(max_exp=5, paired_feedback=True),
            d=2,
            successful_directions=[],
        )
        self.assertEqual(candidates(p, np.array([3, 0])).tolist(), [[0, 1], [0, 2]])
        self.assertFalse(candidates(p, np.array([3, 5])).size)
        self.assertTrue(np.all(candidates(p, np.array([2, 0]))[:, 0] <= 1))

    def test_masks_have_distinct_c_heads(self):
        p = SimpleNamespace(
            c=SimpleNamespace(max_exp=3, paired_feedback=True), d=4, successful_directions=[]
        )
        for limits in product(range(4), repeat=4):
            p.scale_limits = np.array(limits)
            d = candidates(p, np.zeros(4, dtype=int))
            if d.size:
                self.assertTrue((d <= p.scale_limits).all())
                self.assertEqual(len(output_heads(d, p.scale_limits > 0)), len(d))
                self.assertTrue((d.sum(axis=1) > 0).all())

    def test_initially_single_and_periodic(self):
        grid = Grid(
            FineFrame((20, 90), (8, 31)), StateDomain(((0, 10), (0, 360)), periodic=(1,))
        )
        self.assertEqual(grid.caps(4).tolist(), [0, 2])
        for angle, k in [(-1, 3), (360, 0), (721, 0), (100, 1)]:
            p = grid.fine((12, 8), grid.frame.local((1, angle)))
            self.assertEqual(p, (0, k))
        self.assertEqual(grid.neighbors([(0, 3)], (0, 0), (0, 0)), [(0, -1)])
        self.assertEqual(
            grid.wrap_law({(("delta", (0, 1)), 1): 1.0}, (0, 3), (0, 0)),
            {(("delta", (0, -3)), 1): 1.0},
        )
        f = MappedField(grid.frame, domain=grid.domain)
        f.view((0, 0)).update_region((0, 3), 0.75, 0)
        self.assertEqual(f.read((3, -1)), 0.75)
        self.assertEqual(f.view((3, 2)).bounds((0, 0)), ((0, 0), (10, 360)))

    def test_non_aligned_boundary_and_live_cache(self):
        for cls in (RegionField, MappedField):
            f = cls(FineFrame((0.4,), (0.31,)), domain=StateDomain(((-1, 1),)))
            f.start_queries()
            fine, coarse = f.view((0,)), f.view((3,))
            self.assertIsNone(fine.get((2,)))
            coarse.update_region((0,), 0.8, 0, 0.25)
            # Fine grid cell [0.91,1.31) has length 0.09 inside [-1,1].
            rho = 0.09 / 2
            self.assertAlmostEqual(fine[2,], 0.8 * rho)
            self.assertAlmostEqual(fine.variances[2,], 0.25 * rho**2)
            self.assertAlmostEqual(sum(fine[i,] for i in range(-3, 3)), 0.8)
            self.assertEqual(f.read((-1,)), 0.8)
            self.assertEqual(f.read((1,)), 0.8)
            self.assertIsNone(f.read((1.01,)))
            self.assertIs(f.view((3,)), f.view((6,)))
            self.assertAlmostEqual(fine.update_region((2,), 0.3, 0.5), (0.3 + 0.8 * rho) / 2)
            coarse.update_region((0,), -0.7, 0)
            f.compact()
            if isinstance(f, MappedField):
                f.release_queries()
            self.assertAlmostEqual(fine[2,], -0.7 * rho)
            clone = deepcopy(f)
            clone.view((3,)).update_region((0,), 0, 0)
            self.assertEqual(clone.view((0,))[2,], 0)
            self.assertAlmostEqual(fine[2,], -0.7 * rho)

    def test_effective_source_denominator(self):
        f = RegionField(FineFrame((0.25,), (0,)), domain=StateDomain(((0, 1),)))
        # Nominal [-.25,.25), effective [0,.25). Fine cell [0,.125).
        f.view((1,)).update_region((0,), 1, 0)
        self.assertEqual(f.view((0,))[0,], 0.5)
        self.assertEqual(f.view((0,))[1,], 0.5)
        self.assertNotIn((2,), f.view((0,)))
        self.assertEqual(f.view((1,))[0,], 1)

    def test_disk_measure_and_intersection(self):
        self.assertAlmostEqual(disk_area(-1, 1, -1, 1, 1), math.pi)
        self.assertEqual(disk_area(0.8, 1, 0.8, 1, 1), 0)
        for a, b, y, z in [
            (-0.9, 0.45, -0.4, 0.98),
            (0.1, 0.9, 0.03, 0.77),
            (-1, 1, -0.8, 0.7),
        ]:

            def height(x):
                u = math.sqrt(max(0.0, 1 - x * x))
                return max(0.0, min(z, u) - max(y, -u))

            ref = quad(
                height,
                a,
                b,
                points=[
                    x
                    for q in (y, z)
                    for x in (math.sqrt(1 - q * q), -math.sqrt(1 - q * q))
                    if a < x < b
                ],
            )[0]
            self.assertAlmostEqual(disk_area(a, b, y, z, 1), ref, places=7)
        f = MappedField(
            FineFrame((0.5, 0.5), (0.25, 0.25)),
            domain=StateDomain(((-1, 1), (-1, 1)), ((0, 1, 1.0),)),
        )
        f.view((2, 2)).update_region((0, 0), 1, 0)
        fine = f.view((0, 0))
        self.assertAlmostEqual(fine[0, 0], math.sqrt(0.25 / math.pi))
        self.assertAlmostEqual(sum(fine[k] ** 2 for k in product(range(-2, 2), repeat=2)), 1)

    def test_projection_preserves_absorbing_failures(self):
        g = Grid(FineFrame((0.4,), (0.31,)), StateDomain(((-1, 1),)))
        prob = {(("delta", (2,)), 1): 0.75, (("delta", (5,), FAIL), 1): 0.25}
        row = LawRow(0, prob, prob, frozenset())
        lower = LawView((0,), ((-2,), (0,), (1,)), (row,) * 3, 0)
        expected = {(DEAD, 1): 0.75, (("delta", (0,), FAIL), 1): 0.25}
        for projection in (Projection(lower, (3,), g), MatrixProjection(lower, (3,), {}, g)):
            self.assertEqual(projection.mapped, [(0,)] * 3)
            self.assertEqual(projection.law(0, prob), expected)
            self.assertEqual(len(projection.buckets), 1)

    def test_anchor_only_in_invalid_tail_is_not_detected(self):
        f = RegionField(
            FineFrame((0.4,), (0.31,)),
            [AnchorRegion((1.1,), (1.2,), 1)],
            domain=StateDomain(((-1, 1),)),
        )
        self.assertIsNone(f.view((3,)).anchor((0,)))
        self.assertIsNone(f.view((0,)).anchor((2,)))

    def test_r209_protocol_and_real_projection(self):
        for group in ("a", "b"):
            self.assertEqual(len(tasks(group)), 14)
            self.assertEqual({t for _, t in tasks(group)}, set(TASKS))
            self.assertFalse(set(TEST).intersection(c for c, _ in tasks(group)))
        p = make(2087401, "still", "bounded", RegionPlanner)
        e = p.boundary.env
        e.begin()
        seen = []

        def record(levels, g, phase):
            if phase != "begin":
                return
            for i, n in p.regions.grid.axes.items():
                self.assertLessEqual(g.exp[i], n)
                if g.exp[i] == n:
                    seen.append(i)
                    self.assertEqual({pt[i] for pt in g.points}, {0})
                    lo, hi = g.regions.bounds(g.points[g.root])
                    self.assertEqual((lo[i], hi[i]), e.state_domain.intervals[i])

        p.observe_backup = record
        d = p.plan()
        self.assertGreater(len(d.credits), 0)
        self.assertTrue(seen)
        p.execute(d)
        self.assertEqual(e.steps, 1)
