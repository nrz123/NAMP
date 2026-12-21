"""Frozen depth comparisons must distinguish longer walks from nominal caps."""

import unittest
from dataclasses import replace

from benchmarks.hover194 import ARMS, agreement, contrast
from benchmarks.hover194_paths import long_paths, stop
from experiments.hover180 import CFG
from experiments.hover194 import CASES, CLOCKS, FRESH, HISTORICAL, MAIN, WIDE, config, jobs


class DepthTest(unittest.TestCase):
    def test_only_depth_and_explicit_panel_cap(self):
        target = replace(CFG, fit=False, interp_budget=0)
        self.assertEqual(len(set(CASES)), len(HISTORICAL) + len(FRESH))
        self.assertEqual(target.budget_cap, 10)
        for arm in ARMS:
            cfg = config(arm)
            self.assertEqual(cfg.budget_cap, 24 if arm in WIDE else 10)
            self.assertEqual(cfg.depth, 12 if arm in CLOCKS else int(arm[1:]))
            self.assertEqual(
                replace(cfg, depth=target.depth, budget_cap=target.budget_cap), target
            )
        with self.assertRaises(ValueError):
            config("w17")

    def test_frozen_streams_receive_balanced_orders(self):
        order = list(jobs(None, MAIN, HISTORICAL, False))
        for parity in (0, 1):
            counts = [
                sum(c % 2 == parity and a == arm for _, c, a, _ in order[:: len(MAIN)])
                for arm in MAIN
            ]
            self.assertLessEqual(max(counts) - min(counts), 1)
        self.assertEqual(len(list(jobs(None, ARMS, [1], True))), len(ARMS) - len(CLOCKS))

    def test_stop_at_transition_not_nominal_depth(self):
        g = dict(points=[[0], [1], [2]], rows=[])
        self.assertEqual(stop(g, 12), "root_anchor")
        g["rows"] = [[0, 1, [[[1], 0, 1]]], [1, 2, [[[2], 0, 1]]]]
        self.assertEqual(stop(g, 2), "depth")
        for edge, cause in [
            ([[3], 0, 1], "outside"),
            ([[0], 0, 1], "repeat"),
            ([None, 2, 1], "dead"),
            ([[2], -1, 1], "failure"),
        ]:
            g["rows"][-1][-1] = [edge]
            self.assertEqual(stop(g, 2), cause)

    def test_long_path_needs_one_matching_chain_per_case(self):
        def row(c, depth, same, actual, level=0):
            return dict(
                case=c,
                level=level,
                top=level == 3,
                raw=depth,
                strict=depth,
                same=same,
                realized=actual,
            )

        rows = [
            row(1, 13, 0, 0),
            row(1, 12, 1, 1),
            row(1, 14, 1, 1, 3),
            row(2, 14, 1, 0),
            row(2, 14, 1, 0),
            row(3, 14, 1, 1),
        ]
        x = long_paths("example", "w14", rows)
        self.assertEqual((x["strict_over12"], x["strict_cases"], x["same_cases"]), (4, 3, 2))
        self.assertEqual(
            (x["first_edge_cases"], x["realized_cases"], x["top_cases"]), (1, 0, 1)
        )

    def test_paired_contrast_handles_identical_trials(self):
        cases = [11, 12]
        index = {(c, arm): dict(ok=c % 2) for arm in MAIN for c in cases}
        z = contrast("example", cases, "d14", "d12", "ok", index)
        self.assertEqual((z["ties"], z["delta"], z["p"]), (2, 0, 1))
        x = dict(arm="d12", records=[dict(q=[0, 1], action=1)])
        y = dict(arm="d14", records=[dict(q=[0.1, 1], action=1)])
        with self.assertRaises(AssertionError):
            agreement(11, x, y, ("q", "action"))
