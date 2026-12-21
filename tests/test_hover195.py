"""Audit invariants for the R195 experiment, independent of flight outcomes."""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks.hover195 import bounds
from benchmarks.hover195_geometry import AXES, inspect_round, reduce_points
from benchmarks.hover195_paths import full_counts, same_prefix
from experiments import hover195 as study
from experiments.hover195_switch import SWITCH, picks
from namp.coordinates import FineFrame, project


class TrialTest(unittest.TestCase):
    def test_schedule_and_paired_order(self):
        for i in (6, 8):
            self.assertEqual(study.limits("cut" + str(i), 0), (i, i))
            self.assertEqual(study.limits("bridge" + str(i), 0), (i, 12))
        for a, b in (("lateCut", "cut8"), ("lateBridge", "bridge8")):
            self.assertEqual(study.limits(a, 7), (12, 12))
            self.assertEqual(study.limits(a, 8), study.limits(b, 8))
        self.assertEqual(len(set(study.CASES)), 192)
        jobs = list(study.jobs(None, study.ARMS, study.CASES))
        self.assertEqual(len(set(jobs)), 192 * len(study.ARMS))
        for parity in (0, 1):
            order = Counter(a for _, c, a in jobs[:: len(study.ARMS)] if c % 2 == parity)
            self.assertLessEqual(max(order.values()) - min(order.values()), 1)

    def test_depth_scope_restored_on_interrupt(self):
        cfg = study.config("d12")
        p = SimpleNamespace(c=cfg, boundary=SimpleNamespace(env=SimpleNamespace(steps=0)))

        class Interrupt(Exception):
            pass

        def fail(planner, root):
            self.assertEqual(planner.c.depth, 6)
            raise Interrupt

        def simulate(c, group, audit):
            study.fine.build(p, 0)

        with patch.object(study.fine, "build", fail), patch.object(study, "run", simulate):
            with self.assertRaises(Interrupt):
                study.trial(1, "bridge6")
            self.assertIs(p.c, cfg)
            self.assertIs(study.fine.build, fail)

    def test_geometry_and_untouched_dimensions(self):
        fine = np.zeros((3, 12), dtype=int)
        fine[1, 0] = -1
        fine[2, 1] = 1
        path = [[i] + [0] * 11 for i in (1, 2, 3)]
        frame = FineFrame([1] * 12, [0] * 12)
        env = SimpleNamespace(region_anchor=lambda p: None)
        t = Counter()
        axes = {k: Counter() for k in AXES}
        inspect_round(fine.tolist(), path, [3, 2, 2, 2], frame, env, t, axes)
        self.assertEqual((t["floor"], t["blocked"], t["adjacent_merged"]), (2, 1, 1))
        self.assertEqual((axes["y"]["untouched_edges"], t["at_most2"]), (1, 1))
        points = np.arange(-24, 24).reshape(4, 12)
        delta = np.arange(12) % 4
        self.assertEqual(
            reduce_points(points, delta).tolist(),
            [list(project(p, [0] * 12, delta)) for p in points],
        )

    def test_overrun_and_no_unwitnessed_successor(self):
        r = dict(stop=None, nodes=[[9, 9, 8, 7]], lengths=[[8, 9, 5, 0]], depths=[[8, 8, 4, 0]])
        f = dict(variant="bridge8", records=[r] * 9)
        z = full_counts(f)
        self.assertEqual((z["longer"], z["out_of_time"]), (9, 1))
        r["lengths"][0][1] = 10
        with self.assertRaises(AssertionError):
            full_counts(f)

    def test_same_prefix_includes_source_and_command(self):
        graph = dict(points=[[1], [2]], src=[[0], [1]], rows=[[0, 1, []], [1, 2, []]])
        self.assertTrue(same_prefix([graph], [graph], 2))
        self.assertFalse(same_prefix([graph], [dict(graph, src=[[0], [2]])], 2))
        self.assertFalse(same_prefix([graph], [dict(graph, points=[[1], [3]])], 2))
        self.assertFalse(same_prefix([graph], [graph], 3))

    def test_switch_uses_representatives_and_loss_bound(self):
        f = {a: dict(records=[dict(q=[0] * 16 + [1, 9])] * 9) for a in SWITCH}
        self.assertEqual(set(picks(f).values()), {16})
        self.assertAlmostEqual(bounds(0, 64), 1 - 0.05 ** (1 / 64))
        self.assertEqual(bounds(64, 64), 1)
