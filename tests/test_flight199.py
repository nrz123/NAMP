"""R199 projection geometry, evidence boundaries, unchanged fine and real behavior."""

import unittest
from types import SimpleNamespace

import numpy as np

from benchmarks.flight199_cases import classify
from experiments.flight197_run import measure
from experiments.flight199 import (
    MODES,
    ROOT,
    TEST,
    TRAIN,
    AnchorField,
    Limited,
    bounds,
    covered,
    histogram,
    make,
    read,
    source,
    unanimous,
)
from experiments.flight199_run import capture, planner
from namp.coordinates import FineFrame, project
from namp.feedback import fork
from namp.inheritance import next_offset
from namp.training import _identity, _restore
from scenarios.flight197 import Flight


class GeometryTest(unittest.TestCase):
    def test_exact_preimage_with_phase_and_negative_points(self):
        frame = FineFrame([0.1] * 6, [0] * 6)
        start, mid, final = (0,) * 6, (1,) * 6, (2,) * 6
        offset = next_offset(next_offset(start, start, mid), mid, final)
        self.assertEqual(offset, (3,) * 6)
        for k in range(-10, 11):
            point = project(project((k,) * 6, start, mid), mid, final)
            lo, hi = bounds(frame, (4,) * 6, offset, point)
            self.assertTrue(np.all(lo <= k * 0.1) and np.all(hi > k * 0.1))

    def test_mixed_and_terminal_boxes(self):
        e = Flight(199201, 1.2)
        s = np.r_[e.goal, 0.0, 0.0, 0.0]
        self.assertEqual(covered(e, s - 0.1, s + 0.1), 1)
        self.assertIsNone(covered(e, s - 0.4, s + 0.4))
        s[3] = 0.75
        self.assertIsNone(covered(e, s - 0.01, s + 0.01))
        self.assertEqual(covered(e, s, s + 0.01), -1)
        s[3:] = [0.55, 0.55, 0.0]
        self.assertEqual(covered(e, s - 0.01, s + 0.01), -1)

    def test_histogram_and_unanimity(self):
        rows = [((0,), 0), ((1,), -1), ((1,), 1), ((-3,), 1)]
        h = histogram(rows, (4,), (2,))
        self.assertEqual(h[(0,)], [1, 1, 1])
        self.assertIsNone(unanimous(h[(0,)]))
        self.assertEqual(unanimous(h[(-1,)]), 1)
        self.assertEqual(unanimous([0, 0, 3]), -1)
        self.assertIsNone(unanimous([1, 0, 99]))

    def test_no_anchor_leak_across_passes(self):
        e = Flight(199201, 1.2)
        frame = FineFrame([0.05] * 12, [0] * 12)
        field = AnchorField(frame, (), e.region_anchor)
        view = field.view((1,) * 12)
        field.start_queries()
        graph = SimpleNamespace(offset=(1,) * 12)
        point = (0,) * 12
        for label in (-1, 0, 1, 0):
            view.configure("empirical", graph, [(point, label)])
            self.assertEqual(view.anchor(point), label or None)
            self.assertEqual(view.gather([point])[0], label)
            self.assertIsNone(field.view(point).anchor(point))

    def test_root_only_preserves_other_failures_and_positive_anchors(self):
        e = Flight(199201, 1.2)
        h = [0.1] * 12
        v = AnchorField(FineFrame(h, [0] * 12), (), e.region_anchor).view((1,) * 12)
        root = (0, 0, 0, 0, 0, 5) + (0,) * 6
        g = SimpleNamespace(offset=(1,) * 12, root=0, points=[root])
        v.configure("root_neg", g, None)
        self.assertIsNone(v.anchor(root))
        self.assertEqual(v.anchor((1,) + root[1:]), -1)
        self.assertEqual(v.anchor(tuple(np.rint(e.goal / 0.2).astype(int)) + (0,) * 9), 1)
        e.s[5] = 1.01
        v.configure("root_neg", g, None)
        self.assertEqual(v.anchor(root), -1)

    def test_held_out_state_not_used(self):
        e = Flight(199201, 1.2)
        frame = FineFrame([1.0] * 12, [0] * 12)
        support = [((0,) * 12, 0), ((0,) * 12, -1)]
        z = classify(e, frame, {"exp": [[0] * 12, [1] * 12]}, support)
        self.assertEqual(z["empirical"]["false_fail"], 0)
        self.assertEqual(z["loo"]["false_fail"], 1)


class ControlTest(unittest.TestCase):
    def test_same_history_and_real_event(self):
        for m in MODES:
            p = make(Limited(199201, 3.6), m)
            self.assertEqual(p.boundary.env.event(p.boundary.env.s), 0)
            s = p.boundary.env.s.copy()
            s[:3] = p.boundary.env.goal
            self.assertEqual(p.boundary.env.event(s), 1)
            s[5] = 1.01
            self.assertEqual(p.boundary.env.event(s), -1)
            self.assertTrue(p.direct_interpolation)
            self.assertEqual(p.engine, "direct")

    def test_cache_parity_and_isolation(self):
        p, h = planner(ROOT, TEST.start, 2, "empirical")
        ref = make(Limited(TEST.start, 3.6), "empirical")
        _restore(ref, read(source("a")), _identity(ref))
        ref.branch += 1
        _, a = measure(p, "post")
        _, b = measure(ref, "post")
        for key in ("action", "q", "v", "calls", "paths", "contacts"):
            np.testing.assert_array_equal(a[key], b[key])
        again, h2 = planner(ROOT, TEST.start, 2, "empirical")
        self.assertEqual(h, h2)
        self.assertEqual(again.boundary.env.steps, 0)
        self.assertIsNone(again.memory.field)
        self.assertTrue(all(n.restored for n in again.tree.values()))
        self.assertEqual(fork(again).rule, "empirical")

    def test_zero_displacement_in_fine_trace(self):
        # The sixth decision has a fine ordinary zero move stored as DEAD.
        p, _ = planner(ROOT, 199216, 2, "root_neg")
        for _ in range(5):
            d, _ = measure(p, "post")
            self.assertEqual(p.execute(d), 0)
        clean = fork(p)
        d, a = measure(clean, "post")
        other, b, parts = capture(p, "post", all_passes=True)
        self.assertEqual(d.action, other.action)
        self.assertEqual(a["contacts"], b["contacts"])
        np.testing.assert_array_equal(a["q"], b["q"])
        self.assertEqual(len(parts), len(d.passes))
        self.assertTrue(any(g["goal"] for row in parts for g in row))

    def test_snapshots_and_seeds(self):
        for g in TRAIN:
            parent = read(source(g))
            self.assertFalse(set(TEST) & set(TRAIN[g]))
            for m in MODES:
                child = read(ROOT / m / g / "learned.json.gz")
                self.assertEqual(child["branch"], parent["branch"] + len(TRAIN[g]))
                self.assertGreater(child["updates"], parent["updates"])
                self.assertEqual(parent["identity"], child["identity"])
