"""Real-state origins, global inheritance and R213 flight protocol."""

import unittest
from copy import deepcopy

import numpy as np

from experiments.flight213 import Frozen, make
from experiments.flight213_run import Geometry
from namp import AnchorRegion, RegionField, RegionPlanner, StateDomain
from namp.coordinates import FineFrame, nearest_vertex
from namp.mapped import MappedField
from namp.signed import Signed
from scenarios.tanks import Dual


class OriginTests(unittest.TestCase):
    def test_world_boxes_survive_same_local_index_and_compaction(self):
        for cls in (RegionField, MappedField):
            field = cls(FineFrame((1,), (0.25,)), moving=True)
            v = field.view((0,))
            v.update_region((0,), 0.8, 0)
            field.finish_action()
            field.recenter(FineFrame((1,), (2.1,)))
            self.assertIsNone(v.get((0,)))
            v = field.view((0,))
            self.assertEqual(v.provenance((-2,)), "inherited")
            self.assertEqual(v[-2,], 0.8)
            self.assertIsNone(v.get((0,)))
            v.update_region((0,), -0.5, 0)
            field.compact()
            self.assertEqual(field.box_count, 2)
            self.assertEqual(field.read((0.25,)), 0.8)
            self.assertEqual(field.read((2.1,)), -0.5)
            self.assertIsNone(field.read((1.0,)))
            fork = deepcopy(field)
            fork.recenter(FineFrame((1,), (0.25,)))
            self.assertEqual(fork.view((0,)).provenance((0,)), "local")
            fork.view((0,)).update_region((0,), 0.2, 0)
            self.assertEqual(field.read((0.25,)), 0.8)
            self.assertEqual(fork.partition().lookup((0.25,)).value, 0.2)

    def test_shifted_clipped_parent_transfer_and_signed_channels(self):
        f = MappedField(
            FineFrame((1, 1), (0.5, 0)), moving=True, domain=StateDomain(((0, 10), None))
        )
        f.view((1, 0)).update_region((0, 0), 0.9, 0, 0.25)
        ledger = Signed("scalar")
        ledger.records[1] = (1, 0.1, 0, 1)
        ledger.begin(1)
        f.recenter(FineFrame((1, 1), (1.75, 0)))
        v = f.view((0, 0))
        rec = v.lookup((0, 0))
        # Source [0,1.5), target [1.25,2.25), intersection length 0.25.
        rho = (0.25 / 1.5) ** 0.5
        self.assertAlmostEqual(rec.value, 0.9 * rho)
        self.assertAlmostEqual(rec.variance, 0.25 * rho**2)
        np.testing.assert_allclose(ledger.read(v, (0, 0), rec), (rho, 0.1 * rho, 0, 0))
        self.assertEqual(v.provenance((0, 0)), "inherited")
        self.assertAlmostEqual(v.update_region((0, 0), 0.1, 0.5), 0.45 * rho + 0.05)
        self.assertEqual(v.provenance((0, 0)), "local")
        self.assertEqual(f.read((0.25, 0)), 0.9)

    def test_periodic_root_seam_and_state_translation(self):
        frame = FineFrame((1,), (7.75,))
        domain = StateDomain(((0, 8),), periodic=(0,))
        f = MappedField(frame, moving=True, domain=domain)
        for x in (7.75, 0.1, -0.25):
            local = frame.local((x,))
            self.assertEqual(f.grid.fine(nearest_vertex(local), local), (0,))
        f.view((1,)).update_region((0,), 1, 0)
        self.assertEqual(f.read((0.1,)), 1)
        self.assertEqual(f.read((7.9,)), 1)
        f.recenter(FineFrame((1,), (0.5,)))
        self.assertAlmostEqual(f.view((0,))[0,], 0.375)
        h = MappedField(
            frame, anchors=[AnchorRegion((0.1,), (0.2,), 1)], moving=True, domain=domain
        )
        self.assertEqual(h.view((0,)).anchor((0,)), 1)

    def test_decisions_center_all_scales_including_repeated_passes(self):
        p = make(213202, "forward", "centered", Frozen)
        f = p.regions
        e = p.boundary.env
        for _ in range(3):
            p.observe_backup = Geometry(p)
            d = p.plan()
            self.assertEqual(p.boundary.frame.origin, tuple(e.feat(e.s)))
            self.assertEqual(p.boundary.point(p.plan_root), (0,) * 12)
            self.assertEqual(len(p.observe_backup.rows), len(d.passes))
            self.assertTrue(
                all(c and not o for levels in p.observe_backup.rows for c, o, _, _ in levels)
            )
            self.assertIs(p.regions, f)
            p.execute(d)
            self.assertEqual(f.inherited_through, f.revision)
        self.assertGreater(p.metrics["prior_calls"], 0)
        self.assertTrue(p.limit_by_span)
        self.assertTrue(RegionPlanner(Dual(5)).center_on_state)

    def test_old_geometry_case(self):
        p = make(212226, "middle", "centered", Frozen)
        e = p.boundary.env
        e.s[1] = 0.646495636464624
        p._center_chart()
        view = p.regions.view((1, 3, 1) + (0,) * 9)
        lo, hi = view.bounds((0,) * 12)
        self.assertAlmostEqual(lo[1], -0.4480447021459971)
        self.assertAlmostEqual(hi[1], 1.741035975075245)
        self.assertNotEqual(view.anchor((0,) * 12), 1)
