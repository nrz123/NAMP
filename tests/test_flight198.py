"""Cross-check clocks, first-arrival diagnostics, and unchanged on-policy choices."""

import unittest
from types import SimpleNamespace

import numpy as np

from benchmarks.flight198_feedback import sign
from benchmarks.flight198_motion import along, cell, dwell, geometry
from experiments.flight197_run import measure
from experiments.flight198 import CONFIG, MODES, ROOT, TEST, TRAIN, read, sampling, source
from experiments.flight198_run import planner
from experiments.flight198_trace import capture, extract
from namp import reliability, search
from namp.coordinates import FineFrame
from namp.feedback import fork
from namp.puct import PUCT


class TimeTest(unittest.TestCase):
    def test_incomplete_residence(self):
        times, censored = dwell([0, 0, 1, 1, 1, 4, 4])
        self.assertEqual(times, {2: 1, 3: 1})
        self.assertEqual(censored, 1)
        self.assertEqual(dwell([0, 0, 0]), ({}, 2))

    def test_phase_rounds_each_projection(self):
        frame = FineFrame([1.0], [0.0])
        self.assertEqual(cell(frame, [[0], [1], [2]], [1.0]), (1,))
        self.assertEqual(cell(frame, [[0], [2]], [1.0]), (0,))

    def test_hold_until_first_exit(self):
        e = SimpleNamespace(
            s=np.zeros(1), limit=8, transition=lambda s, a: s + a, event=lambda s: 0
        )
        frame = FineFrame([1.0], [0.0])
        path = dict(exp=[[0]], root=[0], modal=[[[1], 0, 1.0, 0.4, False]])
        r = along(e, frame, path, wind=False)
        self.assertEqual(r["one"], 0)
        self.assertEqual(r["k2"], 1)
        self.assertEqual(r["delayed"], 1)
        path["modal"][0][3] = -0.4
        self.assertEqual(along(e, frame, path, wind=False)["other"], 1)
        path["modal"][0][3] = 0.0
        self.assertEqual(along(e, frame, path, wind=False)["unresolved"], 1)

    def test_terminal_conflict_is_a_mismatch(self):
        e = SimpleNamespace(
            s=np.zeros(1), limit=2, transition=lambda s, a: s + a, event=lambda s: 0
        )
        path = dict(exp=[[0]], root=[0], modal=[[[1], 1, 1.0, 1.0, True]])
        r = along(e, FineFrame([1.0], [0.0]), path, wind=False)
        self.assertEqual((r["grid_one"], r["one"], r["terminal_conflict"]), (1, 0, 1))

    def test_modal_and_goal_branch_differ(self):
        g = dict(
            points=[(0,), (1,)],
            root=0,
            exp=[0],
            src=[(1,), (2,)],
            positive=0.2,
            root_code=0,
            rows=[(0, 1, [[[1], 0, 0.8], [[3], 1, 0.2]]), (1, 2, [[[4], 0, 1.0]])],
            parts=[[], []],
        )
        paths = extract([g])
        self.assertEqual(len(paths["modal"]), 2)
        self.assertEqual(paths["goal"][0], 0.2)
        self.assertEqual(len(paths["goal"][1]), 1)

    def test_geometry_changes_only_expanded_axis(self):
        frame = FineFrame([1.0, 1.0], [0.0, 0.0])
        states = [[0, 0], [1, 1], [2, 2]]
        pts, err = geometry(frame, [[0, 0], [1, 0]], states)
        np.testing.assert_array_equal(pts, [[0, 0], [1, 1], [1, 2]])
        np.testing.assert_array_equal(err, [[1, 0], [1, 0]])


class SamplingTest(unittest.TestCase):
    def test_update_threshold(self):
        self.assertEqual(sign(CONFIG.rank_min), 0)
        self.assertEqual(sign(-CONFIG.rank_min * 2), -1)

    def test_unmodified_current_decision(self):
        base = planner(ROOT, TEST.start, 2, "parent")
        base.explore = True
        old = (search.choose_direction, PUCT.rank, reliability.choose)
        q = []
        dist = []
        for mode in MODES:
            p = fork(base)
            with sampling(mode):
                d, r = measure(p, "parent")
            q.append((d.action, r["paths"], r["q"].tolist()))
            cred = d.credits[0]
            dist.append(sum(abs(cred.direction - cred.alternative().direction)))
            self.assertEqual(old, (search.choose_direction, PUCT.rank, reliability.choose))
        self.assertEqual(q[0], q[1])
        self.assertEqual(q[0], q[2])
        self.assertGreaterEqual(dist[2], dist[1])

    def test_graph_snapshot_is_read_only(self):
        p = planner(ROOT, TEST.start, 1, "parent")
        _, base = measure(fork(p), "parent")
        _, obs, passes = capture(p, "parent")
        for key in ("action", "q", "v"):
            np.testing.assert_array_equal(base[key], obs[key])
        self.assertEqual(len(passes), 1)
        self.assertEqual(obs["calls"], base["calls"])

    def test_streams_continued(self):
        for g in TRAIN:
            parent = read(source(g))
            self.assertFalse(set(TEST) & set(TRAIN[g]))
            for m in MODES:
                child = read(ROOT / m / g / "learned.json.gz")
                self.assertEqual(child["identity"], parent["identity"])
                self.assertEqual(child["branch"], parent["branch"] + len(TRAIN[g]))
                self.assertGreater(child["updates"], parent["updates"])
