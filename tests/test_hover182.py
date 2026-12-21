import unittest
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from benchmarks.hover182_stats import interval, signed_p
from benchmarks.hover182_verify import check_path, replay
from experiments import hover181
from experiments.hover180 import CFG, FINE, TEST, TRAIN
from experiments.hover180_run import Meter
from experiments.hover182 import CASES, CORE, GRIDS, LIMITS, arms, meter, setup, specs
from namp.diffusion import ForwardChain


class TestHover182(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(set(CASES).difference(hover181.CASES, TEST, *TRAIN.values())), 64)
        self.assertEqual(len(CORE), 32)
        schedule = list(specs(Path("."), CASES, (*LIMITS, "trace")))
        self.assertEqual(len(schedule), 896)
        self.assertEqual(len(set(schedule)), len(schedule))
        self.assertEqual(len(arms(CASES[0])), 6)
        self.assertEqual(len(arms(CASES[-1])), 2)
        self.assertEqual(sum(hover181.stream(c) == "a" for c in CASES), 32)

    def test_frames(self):
        for grid in GRIDS:
            p, m = setup(Meter(182001), grid + "_full")
            q, n = setup(Meter(182001), grid + "_fine")
            self.assertEqual(q.c, FINE)
            self.assertEqual(p.c, CFG)
            self.assertEqual(replace(q.c, max_scales=p.c.max_scales), p.c)
            self.assertEqual(p.boundary.frame, q.boundary.frame)
            self.assertEqual(m["used"], n["used"])
            self.assertEqual(p.boundary.env.calls, 57)
            self.assertEqual(q.boundary.env.calls, 57)

    def test_meter_scope(self):
        fn = ForwardChain.advance
        decide = hover181.decide
        with meter() as data:
            self.assertIsNot(ForwardChain.advance, fn)
            self.assertEqual(hover181.decide(None, None, None, None, 0)[3], "cpu")
            self.assertEqual(data, [[0, 0, 0, 0]])
        self.assertIs(ForwardChain.advance, fn)
        self.assertIs(hover181.decide, decide)

    def test_pairing(self):
        self.assertAlmostEqual(signed_p([1] * 9 + [-1] * 2 + [0] * 21), 0.0654296875)
        self.assertEqual(signed_p([0] * 64), 1)
        self.assertAlmostEqual(signed_p([1] * 64), 2**-63, places=25)
        self.assertEqual(interval([1, 2, 3, 4], [1, 0, 1, 0]), dict(delta=0.5, lo=0.5, hi=0.5))

    def test_paths(self):
        check_path([[]] * 4, "auto_fine")
        check_path([[[1] * 12, [3] * 12]] * 3, "base_full")
        with self.assertRaises(AssertionError):
            check_path([[]] * 3, "auto_full")
        with self.assertRaises(AssertionError):
            check_path([[[2] * 12]] * 4, "auto_fine")

    def test_timeout(self):
        record = dict(cpu=1.505, wall=1.7, calls=1200, work=[9, 20, 110, 990], stop="cpu")
        z = dict(
            case=182001, arm="auto_full", mode="main", limit=1.5, init=0.1, records=[record]
        )
        row = replay(defaultdict(list), z, "main", dict(complete=1, strict=1))
        self.assertEqual(
            (row["nodes"], row["ok"], row["delivered"], row["strict"]), (119, 0, 0, 0)
        )
        record.update(action=[0] * 4)
        with self.assertRaises(AssertionError):
            replay(defaultdict(list), z, "main", dict(complete=1))
