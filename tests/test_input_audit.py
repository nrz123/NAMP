"""只检查诊断工具。核心算法和正式存档不写入。"""

import unittest
from copy import deepcopy
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("mujoco"), "needs experiment dependencies")
class AuditTest(unittest.TestCase):
    def test_reverse_labels(self):
        from benchmarks.input_labels import canonical

        row = dict(direction=[1, 0], alternative=[0, 1], target=[1, 0], other=[0, 1], gap=0.4)
        other = dict(
            direction=[0, 1], alternative=[1, 0], target=[0, 1], other=[1, 0], gap=-0.4
        )
        self.assertEqual(canonical(row), canonical(other))
        self.assertNotEqual(canonical(row), canonical(dict(other, gap=0.4)))

    def test_sparse_mass(self):
        from benchmarks.input_labels import overlap, vector

        x = vector([[0, 0, 1], [1, 1, 0.5], [1, 0, -1]])
        y = vector([[0, 0, 1], [0, 2, 0.5], [1, 0, -1]])
        self.assertEqual(len(x), 2)
        self.assertAlmostEqual(overlap(x, y), 2 / 3)
        self.assertEqual(overlap(y, y), 1.0)
        self.assertIsNone(overlap({}, {}))

    def test_shared_winners_and_tolerance(self):
        from benchmarks.input_audit import score_pair

        values = [[1.0, 0.9, 1.0], [0.8, 1.0, 1.0]]
        self.assertFalse(score_pair(values, [0, 1, 2])["conflict"])
        r = score_pair(values, [0, 1])
        self.assertEqual(r["left"], (0,))
        self.assertEqual(r["right"], (1,))
        self.assertAlmostEqual(r["min_loss"], 0.05)
        self.assertFalse(score_pair(values, [0, 1], eps=0.11)["conflict"])

    def test_fixed_grid_for_distinct_states(self):
        from experiments.input_grid import CASES, prepare

        for t in ("buffer", "servo"):
            a, b = (prepare(t, "a", CASES[0], 2, side)[0] for side in (-1, 1))
            self.assertEqual(
                a.boundary.point(a.boundary.root()), b.boundary.point(b.boundary.root())
            )
            self.assertFalse(np.array_equal(a.boundary.env.s, b.boundary.env.s))

    def test_shadow_scope(self):
        from experiments.input_grid import first, prepare
        from namp import search
        from namp.feedback import fork
        from namp.training import _digest, _identity, _snapshot

        p, _ = prepare("servo", "a", 157101, 2, -1)
        choose = search.choose_direction
        initial = _digest(_snapshot(p, _identity(p), 0))
        original = fork(p).plan()
        d, seen = first(fork(p), 5)
        self.assertIs(search.choose_direction, choose)
        self.assertEqual(d.credits[0].direction.tolist(), [2, 2, 2])
        self.assertEqual(original.credits[0].matrix.toarray().tolist(), seen["matrix"])
        self.assertEqual(initial, _digest(_snapshot(p, _identity(p), 0)))

    def test_tree_is_complete_and_nonanticipating(self):
        from benchmarks.input_audit import mean_value
        from experiments.input_grid import enumerate_tail, first, prepare

        p, _ = prepare("servo", "a", 157101, 2, -1)
        r = dict(task="servo", case=157101, state=p.boundary.env.s.tolist())
        d, _ = first(p, 5)
        paths = list(enumerate_tail(p, d))
        self.assertTrue(np.isfinite(mean_value(r, paths)))
        self.assertEqual(len(paths), 9)
        with self.assertRaises(AssertionError):
            mean_value(r, paths[:-1])
        broken = deepcopy(paths)
        broken[1]["actions"] = ([0.75], *broken[1]["actions"][1:])
        with self.assertRaises(AssertionError):
            mean_value(r, broken)
