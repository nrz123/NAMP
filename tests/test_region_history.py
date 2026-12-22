"""Cross-action value lifetime, lossless overlay cleanup and disjoint snapshot semantics."""

import unittest
from itertools import product

import numpy as np

from namp import AnchorRegion, RegionField, RegionPlanner, feedback
from namp.coordinates import FineFrame
from namp.partition import Partition, Tile, coalesce
from namp.regions import Estimate
from scenarios.tanks import Dual


def new_field(dim=1, indexed=True, anchors=()):
    field = RegionField(FineFrame((1.0,) * dim, (0.0,) * dim), anchors)
    if indexed:
        field.start_queries()
    return field


class HistoryTests(unittest.TestCase):
    def test_only_real_execution_marks_the_boundary(self):
        p = RegionPlanner(Dual(5), engine="batch")
        f = p.regions
        d = p.plan()
        self.assertEqual(f.inherited_through, 0)
        revision = f.revision
        self.assertGreater(revision, 0)
        shadow = feedback.fork(p)
        p.execute(d)
        self.assertIs(p.regions, f)
        self.assertEqual(f.inherited_through, revision)
        self.assertEqual(f.revision, revision)
        self.assertEqual(shadow.regions.inherited_through, 0)
        with self.assertRaises(RuntimeError):
            p.execute(d)
        k = p.boundary.point(p.boundary.root())
        v = f.view(p.fine_exp)
        expected = v.get(k, 0.0)
        next_decision = p.plan()
        self.assertEqual(next_decision.passes[0]["before"], expected)
        self.assertEqual(f.inherited_through, revision)
        self.assertGreater(f.revision, revision)
        self.assertEqual(shadow.regions.revision, revision)

    def test_center_hit_does_not_prove_containment(self):
        for indexed in (True, False):
            f = RegionField(
                FineFrame((1,), (0,)), [AnchorRegion((0.1,), (0.2,), -1)], legacy_regions=True
            )
            if indexed:
                f.start_queries()
            fine, coarse = f.view((0,)), f.view((1,))
            fine.update_region((-1,), 0.9, 0.5)
            fine.update_region((0,), 0.5, 0.5)
            f.finish_action()
            # [-1,1) covers center -1 but leaves [-1.5,-1) exposed.
            self.assertAlmostEqual(coarse.update_region((0,), 0.1, 0.5), 0.3)
            self.assertEqual(f.compact(), 1)
            self.assertEqual(f.box_count, 2)
            self.assertAlmostEqual(f.read((-1.25,)), 0.9)
            self.assertAlmostEqual(f.read((-1.0,)), 0.3)
            self.assertEqual(f.read((0.1,)), -1.0)
            self.assertIsNone(f.read((1.0,)))
            self.assertEqual(f.revision, 3)
            self.assertAlmostEqual(fine.update_region((0,), 0.1, 0.5), 0.2)

    def test_more_than_one_page_and_repeated_overwrites(self):
        f = new_field()
        fine = f.view((0,))
        for i in range(4100):
            fine.update_region((i,), i, 0)
        self.assertTrue(f._pages)
        self.assertEqual(fine[0,], 0.0)
        self.assertEqual(fine[4099,], 4099.0)
        fine.update_region((0,), -1.0, 0.0)
        f.finish_action()
        self.assertEqual(fine[0,], -1.0)
        self.assertEqual(f._indexed_records, 4100)
        self.assertEqual(f.revision, 4101)
        small = new_field()
        for _ in range(80):
            small.view((0,)).update_region((0,), 0.4, 0.75)
        small.finish_action()
        self.assertEqual(small._indexed_records, 1)
        self.assertEqual(small.inherited_through, 80)
        wide = small.view((7,))
        wide.update_region((0,), 0.7, 0.0)
        self.assertIsNone(small._index)
        self.assertEqual(small.compact(), 1)
        self.assertEqual(small.read((20.0,)), 0.7)

    def test_random_repeated_compaction_vs_literal_overlay(self):
        a, b = new_field(3), new_field(3, False)
        rng = np.random.default_rng(187)
        for t in range(190):
            exp = tuple(rng.integers(0, 4, 3))
            pt = tuple(rng.integers(-2, 3, 3))
            val = rng.uniform(-1, 1)
            v, w = a.view(exp), b.view(exp)
            self.assertEqual(
                v.update_region(pt, val, 0.6, 0.1), w.update_region(pt, val, 0.6, 0.1)
            )
            if t % 10 == 0:
                a.compact()
                partition = a.partition()
                for x in product(range(-2, 3), repeat=3):
                    self.assertEqual(a._latest(x), b._latest(x))
                    tile = partition.lookup(x)
                    rec = b._latest(x)
                    self.assertEqual(
                        None if tile is None else (tile.value, tile.variance),
                        None if rec is None else (rec.value, rec.variance),
                    )
                for x in [*v.bounds(pt), *rng.uniform(-5, 5, (20, 3))]:
                    self.assertEqual(a.read(x), b.read(x))

    def test_small_pieces_fuse_without_changing_risk_or_filling_holes(self):
        field = new_field(2)
        coarse = field.view((2, 2))
        fine = field.view((0, 0))
        coarse.update_region((0, 0), 0.7, 0.0, 0.04)
        fine.update_region((0, 0), -0.4, 0.0, 0.04)
        snapshot = field.partition()
        self.assertEqual(len(snapshot.boxes), 5)
        self.assertEqual(snapshot.lookup((0, 0)).value, -0.4)
        self.assertEqual(snapshot.lookup((1, 1)).value, 0.7)
        fine.update_region((0, 0), 0.7, 0.0, 0.08)
        self.assertEqual(len(field.partition().boxes), 5)
        fine.update_region((0, 0), 0.7, 0.0, 0.04)
        joined = field.partition()
        self.assertEqual(len(joined.boxes), 1)
        self.assertEqual(joined.merged, 4)
        self.assertEqual(snapshot.lookup((0, 0)).value, -0.4)
        self.assertEqual(
            len(coalesce([Tile((0, 0), (1, 1), 0.0, 0.0), Tile((1, 1), (2, 2), 0.0, 0.0)])), 2
        )

    def test_compaction_only_under_pressure_and_session_isolation(self):
        f = new_field()
        fine = f.view((0,))
        for k in range(1100):
            fine.update_region((k,), 0.8, 0.5)
        coarse = f.view((1,))
        coarse.update_region((0,), 0.1, 0.5)
        self.assertEqual(f.finish_action(), 0)
        self.assertEqual(f.box_count, 1101)
        self.assertEqual(f.compact(), 1)
        self.assertEqual(f.box_count, 1100)
        self.assertAlmostEqual(fine.update_region((0,), 0.3, 0.5), 0.2625)
        self.assertIsNone(new_field().read((0.0,)))
        with self.assertRaises(ValueError):
            Partition(0)

    def test_partition_has_no_overlap_and_keeps_half_cells(self):
        t = Partition(2)
        reference = {}
        rng = np.random.default_rng(1871)
        for i in range(60):
            c = tuple(map(int, rng.integers(-3, 4, 2)))
            w = tuple(map(int, 2 ** rng.integers(0, 3, 2)))
            v = Estimate(i % 3, 0.3, i + 1)
            t.store(c, w, v)
            for x in product(*(range(2 * y - a, 2 * y + a) for y, a in zip(c, w))):
                reference[x] = v.value
            if i % 4 == 0:
                t.finish_action()
            cells = {}
            for tile in t.boxes.values():
                for x in product(*(range(a, b) for a, b in zip(tile.lo, tile.hi))):
                    self.assertNotIn(x, cells)
                    cells[x] = tile.value
            self.assertEqual(cells, reference)


if __name__ == "__main__":
    unittest.main()
