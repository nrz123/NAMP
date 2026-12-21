"""Mechanism and measurement checks for direct, multi-successor planning."""

import unittest
from collections import Counter
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks.hover196_paths import donor, graph_rows, supports
from benchmarks.hover196_stats import drift, signed_p
from experiments.hover196 import ARMS, CASES, CFG, Hover, config, jobs, trial
from experiments.hover196_trace import borrowed, mapped
from namp import RegionPlanner
from namp.abstraction import _interpolate
from namp.coordinates import FineFrame
from namp.graph import DEAD, FAIL, UNKNOWN, move
from namp.training import _digest


class Recovery(unittest.TestCase):
    def test_inverse_distances_and_donor_events(self):
        def row(label):
            law = {(label, 1): 1.0}
            return SimpleNamespace(law=law, holdout=law)

        g = SimpleNamespace(
            points=[(5,), (8,), (9,), (6,)],
            n=4,
            rows=[
                [row(DEAD)],
                [row(("delta", (-1,)))],
                [row(("delta", (1,)))],
                [row(("delta", (2,), FAIL))],
            ],
        )
        r = _interpolate(
            SimpleNamespace(c=CFG, gamma=0.99, layer_decay=0.99), g, (10,), [0] * 4
        )
        self.assertTrue(r.inferred)
        self.assertAlmostEqual(r.prob[("delta", (1,)), 1], 4 / 7)
        self.assertAlmostEqual(r.prob[("delta", (-1,)), 1], 2 / 7)
        self.assertAlmostEqual(r.prob[("delta", (2,), UNKNOWN), 1], 1 / 7)
        self.assertNotIn((DEAD, 1), r.prob)
        self.assertFalse(r.front or r.anchors or r.rewards)
        self.assertEqual(borrowed(FAIL), UNKNOWN)
        self.assertEqual(mapped(move((1,), (2,)), (1,), (0,), (1,)), DEAD)

    def test_activation_and_budgets(self):
        with self.assertRaises(ValueError):
            RegionPlanner(Hover(192201), CFG, engine="mapped", direct_interpolation=True)
        for a, (p, q, on) in ARMS.items():
            cfg = config(a)
            self.assertEqual((cfg.nearest_g, cfg.interp_budget, cfg.depth), (3, 4 * on, q))
            self.assertEqual((cfg.budget, cfg.budget_cap, cfg.max_scales), (8, 10, 4))
            self.assertTrue(cfg.independent_interp)
        schedule = list(jobs(None, tuple(ARMS), CASES))
        self.assertEqual(len(set(schedule)), 256 * 8)
        for parity in (0, 1):
            order = Counter(a for _, c, a in schedule[::8] if c % 2 == parity)
            self.assertEqual(set(order.values()), {16})

    def test_interpolation_is_coarse_only(self):
        with ExitStack() as stack:
            for name in (
                "sampling.bank",
                "sampling.ensure",
                "sampling.estimate",
                "sampling.raw_row",
                "frontier.find_additions",
            ):
                stack.enter_context(patch("namp." + name, side_effect=AssertionError(name)))
            active = trial(192201, "on8", audit=True)
            plain = trial(192201, "on8", audit=True, reuse=False)
            off = trial(192201, "off8", audit=True)
        for k in ("action", "candidates", "paths", "calls"):
            self.assertEqual(active[k], plain[k])
        self.assertEqual(active["details"]["decision"], plain["details"]["decision"])
        self.assertEqual(active["details"]["direct"]["banks"], 0)
        self.assertEqual(active["details"]["direct"]["refinements"], 0)
        self.assertEqual(off["counts"]["covered"] + off["counts"]["missing"], 0)
        self.assertGreater(active["counts"]["covered"] + active["counts"]["missing"], 0)
        self.assertEqual(active["graphs"][0][0]["src"], off["graphs"][0][0]["src"])
        expanded = False
        for gs in active["graphs"]:
            self.assertTrue(all(not p for p in gs[0]["parts"]))
            for g in gs[1:]:
                rows = graph_rows(g, 12, len(gs[0]["points"]))
                for d, _, edges, parts in rows.values():
                    if d > 9 and parts and len(edges) > 1:
                        expanded = True
                    self.assertAlmostEqual(sum(x[2] for x in edges), 1)
        self.assertTrue(expanded)

    def test_disabled_matches_baseline(self):
        base, off = (trial(192202, a, True) for a in ("base", "off12"))
        self.assertEqual(base["details"]["decision"], off["details"]["decision"])
        self.assertEqual(base["calls"], off["calls"])
        self.assertEqual(_digest(base["graphs"]), _digest(off["graphs"]))

    def test_donor_is_conditioned_on_selected_edge(self):
        self.assertEqual(donor([(0, 2, 0.4), (1, 0, 0.24), (1, 1, 0.36)], 1), 1)
        self.assertEqual(donor([(0, 2, 0.5), (0, 1, 0.5)], 0), 2)

    def test_unconfirmed_terminal_and_broken_prefix_do_not_count(self):
        g = dict(points=[(0,), (1,)], root=0, exp=[0])
        frame = FineFrame([1], [0])
        rows = {(0,): (1, 0, [([1], 5, 1.0)], []), (1,): (2, 1, [([2], 0, 1.0)], [])}
        truth = [([1], 0), ([2], 0)]
        self.assertEqual(supports(truth, frame, [g], rows), 0)
        rows[(0,)][2][0] = ([1], 0, 1.0)
        self.assertEqual(supports(truth, frame, [g], rows), 2)
        self.assertEqual(supports([([1], -1)], frame, [g], rows), 0)

    def test_sign_test_does_not_overflow_with_numpy_deltas(self):
        self.assertEqual(signed_p(np.ones(256)), 2.0**-255)
        self.assertEqual(signed_p(np.zeros(256)), 1.0)
        self.assertEqual(signed_p([1, -1, 0]), 1.0)

    def test_drift_uses_fixed_paths_and_case_clusters(self):
        out = {"drift": []}

        def record(c, it, k, x):
            return dict(
                case=c,
                iteration=it,
                scale=1,
                k=k,
                scaled=x,
                position=x,
                local=x,
                grid=x,
                match=0,
                supported=0,
                consecutive=0,
                inferred=1,
                mass=1,
            )

        drift(
            "test",
            "on8",
            [
                record(196201, 0, 1, 1),
                record(196201, 0, 2, 2),
                record(196201, 1, 1, 70),
                record(196201, 2, 1, 3),
                record(196201, 2, 2, 6),
                record(196202, 0, 1, 1),
                record(196202, 0, 2, 5),
            ],
            out,
        )
        r = next(r for r in out["drift"] if r["fixed"] == r["k"] == 2)
        self.assertEqual((r["cases"], r["paths"]), (2, 3))
        self.assertTrue(np.isclose(r["delta"], 3))
