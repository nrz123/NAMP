"""R167 格内源分布、隔离、统计与计费。"""

import unittest
from collections import Counter
from types import SimpleNamespace

from benchmarks.arrival_audit import mismatch, sign_test
from benchmarks.horizon_paths import advance
from experiments.arrival_audit import CFG, resample, treatment
from experiments.horizon_audit import Meter
from namp import fine, frontier, sampling
from namp.coordinates import FineFrame
from namp.planner import Planner


class ArrivalTest(unittest.TestCase):
    def test_prefix_and_proportions(self):
        dist = ((4, 0.25), (5, 0.75))
        uniform = ((10, 11, 12, 13), (20, 21, 22, 23))
        for bank in (None, uniform):
            large = resample(dist, 4, bank)
            self.assertEqual(resample(dist, 2, bank), tuple(x[:2] for x in large))
        for group in resample(dist, 4):
            self.assertEqual(group.count(4), 1)
            self.assertEqual(group.count(5), 3)
        for group, orig in zip(resample(dist, 4, uniform), uniform, strict=True):
            self.assertEqual(group[1::2], orig[1::2])
            self.assertEqual(set(group[::2]), {4, 5})

    def test_root_samples_are_paid_and_reversible(self):
        p = Planner(Meter(167101), CFG)
        k = p.plan_root = p.boundary.root()
        original = (sampling.bank, sampling.row_key, fine._cached_row, frontier._new_witnesses)
        with treatment("C"):
            self.assertEqual(sampling.bank(p, k), ((k, k), (k, k)))
            start = p.boundary.env.calls
            groups = sampling.raw_row(p, k, p.actions[0])
            self.assertEqual(p.boundary.env.calls - start, 4)
            self.assertEqual(len(set(groups[0] + groups[1])), 1)
        self.assertEqual(
            original,
            (sampling.bank, sampling.row_key, fine._cached_row, frontier._new_witnesses),
        )

    def test_nonroot_cache_tracks_incoming_weights(self):
        p = SimpleNamespace(
            plan_root=0,
            point_budget=4,
            metrics=Counter(),
            c=CFG,
            boundary=SimpleNamespace(point=lambda k: (int(k > 0),), event=lambda k: 0),
        )
        keys = []
        for weights in ({1: 1, 2: 3}, {1: 3, 2: 1}):
            with treatment("C") as stats:
                frontier._new_witnesses(p, {(0,)}, weights)
                keys.append(sampling.row_key(p, 1, (0.0,)))
                self.assertEqual(stats["multiple"], 1)
                self.assertEqual(sampling.bank(p, 1, 4)[0].count(1), weights[1])
                self.assertEqual(sampling.bank(p, 1), sampling.bank(p, 2))
        self.assertNotEqual(*keys)

    def test_mismatch_and_absorption(self):
        frame = FineFrame([4, 1, 1], [0, 0, 0])
        s = (0, 0, 7)
        y = advance(s, 0)
        x = mismatch(frame, s, 0, [[y, y], [y, (13, 0, 8)]])
        self.assertEqual(x["miss"], 0.25)
        self.assertEqual(x["event_error"], 0.25)
        failed = mismatch(frame, (12, 4, 7), 0, [[(14, 4, 8), (13, 4, 8)]] * 2)
        self.assertEqual(failed["miss"], 0)
        self.assertIsNone(failed["dx"])

    def test_pair_is_seed(self):
        self.assertEqual(sign_test([0, 0]), 1)
        self.assertEqual(sign_test([2, 0]), 1)
        self.assertEqual(sign_test([2, 1, 1, 0]), 0.25)
        self.assertEqual(sign_test([-2, 1, 1]), 1)
