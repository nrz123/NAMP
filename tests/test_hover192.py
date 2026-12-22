"""Diagnostic-only R192 switches and read-only replays."""

import unittest
from collections import Counter

import numpy as np

from benchmarks.hover192 import ranking
from benchmarks.hover192_paths import locked_rows
from experiments.hover180 import read
from experiments.hover191 import CASES, ROOT
from experiments.hover192 import CenterField, SplitField
from experiments.hover192_trace import trace
from namp.coordinates import FineFrame, project
from namp.mapped import MappedField


class AuditTests(unittest.TestCase):
    def test_isolate_or_share_center(self):
        for cls, center, neighbor in [
            (MappedField, 0.8, 0.8),
            (CenterField, 0.8, None),
            (SplitField, None, None),
        ]:
            f = cls(FineFrame((1,), (0,)), (), None, True)
            f.start_queries()
            a, b = f.view((0,)), f.view((1,))
            a.prepare([(0,), (-1,)])
            b.update_region((0,), 0.8, 0.25)
            self.assertEqual(a.get((0,)), center)
            self.assertEqual(a.get((-1,)), neighbor)
            f.release_queries()
            f.finish_action()
            f.start_queries()
            self.assertEqual(a.get((-1,)), neighbor)
            self.assertEqual(b.get((0,)), 0.8)

    def test_locked_trajectory_stops_at_repeat(self):
        g = dict(
            points=[[0], [1], [2]],
            root=0,
            locked=[[[[1], 0, 1.0]], [[[0], 0, 1.0]], [[[2], 0, 1.0]]],
        )
        self.assertEqual([x[0] for x in locked_rows(g)], [0, 1])
        g["locked"][0] = [[[1], -1, 1.0]]
        self.assertEqual(len(locked_rows(g)), 1)

    def test_action_rank_tie_and_regret(self):
        x = ranking([1.0, 1.0, 0.0], np.array([0.1, 0.2, -0.4]), [1, 1, 0])
        self.assertEqual(x["top"], 0)
        self.assertAlmostEqual(x["concordance"], 2.5 / 3)
        self.assertAlmostEqual(x["loss"], 0.1)
        self.assertFalse(x["hit"])

    def test_projection_rounding_at_case_192221(self):
        # Recursive half-up rounding can miss the containing cell.
        point = (2,)
        for i in range(3):
            point = project(point, (i,), (i + 1,))
        self.assertEqual(point, (1,))
        self.assertEqual(project((2,), (0,), (3,)), (0,))

    def test_modal_fixed_path(self):
        counts = Counter()
        for c in CASES:
            z = read(ROOT / f"{c}.json.gz")["data"]["main"]["weighted"]
            counts.update(tuple(map(tuple, path)) for r in z["records"] for path in r["paths"])
        path, n = counts.most_common(1)[0]
        self.assertEqual(path, tuple(tuple([0] * 5 + [k] + [0] * 6) for k in (1, 2, 3)))
        self.assertEqual(n, 308)

    def test_observers_preserve_historical_decision(self):
        c = CASES.start
        expected = read(ROOT / f"{c}.json.gz")["data"]["main"]["weighted"]["records"][0]
        z = trace(c, "full")
        self.assertEqual(z["digest"], expected["decision"])
        self.assertEqual(z["calls"], expected["calls"])
        self.assertTrue(all(p["start_calls"] == p["end_calls"] for p in z["probes"]))
