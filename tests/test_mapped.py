"""Regression tests for the incremental region membership cache."""

import unittest
from copy import deepcopy
from random import Random

import numpy as np

from experiments.hover180 import Hover
from experiments.hover184 import run
from namp.coordinates import FineFrame
from namp.mapped import MappedField
from namp.regions import AnchorRegion, RegionField
from namp.training import _digest


def indexed(d, **kwargs):
    f = MappedField(FineFrame((1.0,) * d, (0.0,) * d), **kwargs)
    f.start_queries()
    return f


class MappedTests(unittest.TestCase):
    def test_partial_overlap_half_open_edges_and_zero(self):
        f = indexed(1, anchors=(AnchorRegion((-1,), (0,), -1.0),), legacy_regions=True)
        fine, coarse = f.view((0,)), f.view((2,))
        points = [(i,) for i in range(-8, 8)]
        fine.prepare(dict.fromkeys(points))
        self.assertEqual((f.bound, f.batched, f.batches), (15, 15, 1))
        self.assertNotIn((0,), fine)
        self.assertEqual(fine.moments((0,), 0.6), (0, 0.6))
        self.assertEqual(coarse.update_region((0,), 0, 0.7, 0.4), 0)
        # Three ordinary fine centers and the coarse center, no fixed anchor.
        self.assertEqual(f.rebound, 4)
        self.assertEqual(fine.moments((-2,), 1), (0, 0.4))
        self.assertEqual(fine.moments((-1,), 1), (-1, 0))
        self.assertNotIn((2,), fine)
        self.assertIn((0,), fine)
        self.assertEqual(fine.update_region((0,), 1, 0.25), 0.75)
        self.assertEqual(f.rebound, 6)
        self.assertIs(fine.lookup((0,)), coarse.lookup((0,)))
        self.assertEqual(fine[(1,)], 0)
        self.assertEqual(fine.update_region((-1,), 1, 0), -1)
        self.assertEqual(f.revision, 2)
        self.assertEqual(
            fine.gather([(0,), (-1,), (0,), (7,), (102,)]).tolist(), [0.75, -1, 0.75, 0, 0]
        )
        self.assertEqual(f.bound, 17)
        f.release_queries()
        self.assertEqual(len(f.slots), 0)
        self.assertEqual(fine[(0,)], 0.75)
        self.assertEqual(fine[(-1,)], -1.0)

    def test_local_changes_match_fresh_reads(self):
        rng = Random(188)
        for d in (1, 2, 3):
            f = indexed(d)
            ref = RegionField(f.frame)
            exps = [(0,) * d, (2,) * d, tuple(i % 3 + 1 for i in range(d))]
            for e in exps:
                points = dict.fromkeys(
                    tuple(rng.randint(-8, 8) for _ in range(d)) for _ in range(90)
                )
                f.view(e).prepare(points)
            for i in range(96):
                e = rng.choice(exps)
                v = f.view(e)
                p = tuple(rng.randint(-3, 3) for _ in range(d))
                v.lookup(p)
                n = f.rebound
                # Compute the expected touched set by scanning all active boxes.
                c = v.center(p)

                def touched(u, k):
                    if all(a >= b for a, b in zip(v.width, u.width)):
                        return all(
                            2 * abs(x - y) < a + b
                            for x, y, a, b in zip(u.center(k), c, v.width, u.width)
                        )
                    return all(
                        -w <= 2 * (x - y) < w for x, y, w in zip(u.center(k), c, v.width)
                    )

                count = sum(touched(u, k) for u in f._views.values() for k in u.links)
                args = p, rng.uniform(-1, 1), rng.random(), rng.random()
                self.assertEqual(v.update_region(*args), ref.view(e).update_region(*args))
                self.assertEqual(f.rebound - n, count)
                if i % 23 == 0:
                    f.compact()
                for exp, u in f._views.items():
                    expected = ref.view(exp)
                    for key, r in u.links.items():
                        self.assertEqual(r, expected.lookup(key))
                if i == 47:
                    f.finish_action()
                    f.release_queries()
                    for exp in exps:
                        f.view(exp).prepare(dict.fromkeys((j,) * d for j in range(-10, 10)))

    def test_large_integer_page_fallback_and_fork(self):
        f = indexed(1)
        v = f.view((0,))
        x = 1 << 70
        for i in range(140):
            v.update_region((x + i,), i, 0)
        f.release_queries()
        pts = [(x + i,) for i in range(150)]
        self.assertEqual(v.gather(pts).tolist(), list(range(140)) + [0] * 10)
        self.assertGreaterEqual(f.batched, 150)
        for i in range(4000):
            v.update_region((x,), i, 0)
        self.assertTrue(f._pages)
        f.release_queries()
        self.assertEqual(v.gather(pts).tolist(), [3999] + list(range(1, 140)) + [0] * 10)
        clone = deepcopy(f)
        clone.view((6,)).update_region((x // 64,), -1, 0)
        self.assertIsNone(clone._index)
        self.assertEqual(clone.view((0,))[(x + 31,)], -1 / 64)
        self.assertEqual(clone.view((0,))[(x + 32,)], -1 / 128)
        self.assertEqual(clone.view((0,))[(x + 33,)], 33)
        self.assertEqual(v[(x,)], 3999)
        clone.release_queries()
        self.assertEqual(clone.view((0,))[(x,)], -1 / 64)
        f.compact()
        self.assertFalse(f._pages)
        self.assertEqual(v[(x,)], 3999)

    def test_hover_anchor_mask(self):
        env = Hover(188101)
        features = [np.zeros(12)]
        for col, edge in enumerate((1.5, 1.5, 1, 0.75, 0.75, 1)):
            for sign in (-1, 1):
                for val in (np.nextafter(edge, 0), edge, np.nextafter(edge, np.inf)):
                    a = np.zeros(12)
                    a[col] = sign * val
                    features.append(a)
        self.assertEqual(
            env.region_anchor_many(np.array(features)), [env.region_anchor(a) for a in features]
        )

    def test_full_planner(self):
        base, result = [run(188101, "on_all", "audit", engine=k) for k in ("batch", "mapped")]
        self.assertIsNone(result["stop"])
        for k in ("calls", "graphs", "paths", "action", "candidates", "work"):
            self.assertEqual(_digest(base[k]), _digest(result[k]), k)
        self.assertEqual(base["details"]["decision"], result["details"]["decision"])
        m = result["details"]["mapping"]
        self.assertGreater(m["batched"], 0)
        self.assertGreater(m["rebound"], 0)
        self.assertLess(m["rebound"], m["possible"])


if __name__ == "__main__":
    unittest.main()
