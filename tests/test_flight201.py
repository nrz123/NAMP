"""Stopping is per expansion path and never creates artificial PUCT credits."""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks.flight201_cases import audit_passes
from experiments.flight197_run import measure
from experiments.flight201 import LIMITS, ROOT, TEST, TRAIN, source, stopping
from experiments.flight201_run import observed, planner
from experiments.hover180 import read
from namp import search
from namp.training import _summary


class AnchorGates(unittest.TestCase):
    def test_union_reset_alias_and_no_hidden_search(self):
        p = SimpleNamespace(anchor_ids={(2, 0): 0}, metrics=Counter())
        fine = SimpleNamespace(source_exp=None)
        coarse = SimpleNamespace(source_exp=(0, 0))

        def direction(g, *hits):
            return search.choose_direction(p, g, dict(anchors=set(hits)))

        with patch.object(search, "choose_direction", return_value="go") as choose:
            with stopping("k2"):
                self.assertEqual(direction(fine, 0), "go")
                self.assertEqual(direction(coarse, ("region", (2, 0))), "go")
                self.assertIsNone(direction(coarse, ("region", (4, 0))))
                self.assertEqual(direction(fine), "go")
                self.assertEqual(direction(coarse, ("region", (4, 0))), "go")
                self.assertIsNone(direction(fine, 0, ("region", (4, 0))))
            self.assertIs(search.choose_direction, choose)
            self.assertEqual(choose.call_count, 4)
        self.assertEqual(p.metrics, dict(anchor_stops=2, fine_stops=1))

    def test_fine_only_first_plan(self):
        first, _ = planner(ROOT, TEST.start, 0, "k1")
        ref, _ = planner(ROOT, TEST.start, 0, "fine")
        with stopping("k1"):
            d, r = observed(first)
        self.assertFalse(d.credits)
        self.assertEqual(audit_passes(r, "k1")["fine_stops"], len(d.passes))
        _, z = measure(ref, "post")
        for key in ("q", "v", "contacts", "paths", "action", "calls"):
            np.testing.assert_equal(r[key], z[key])

    def test_fixed_prefix_and_refusal_of_false_stop(self):
        base, _ = planner(ROOT, TEST.start, 2, "fixed")
        alt, _ = planner(ROOT, TEST.start, 2, "k1")
        _, z = measure(base, "post")
        with stopping("k1"):
            d, r = observed(alt)
        self.assertEqual(r["paths"][0], z["paths"][0][:1])
        self.assertEqual(r["contacts"][0], z["contacts"][0][:2])
        self.assertEqual(audit_passes(r, "k1")["expansions"], len(d.credits))
        r["hits"][0][1] = []
        r["contacts"][0][1][0] = 0
        with self.assertRaises(AssertionError):
            audit_passes(r, "k1")

    def test_isolated_warm_starts(self):
        for g, seeds in TRAIN.items():
            parent = _summary(read(source(g)))
            self.assertTrue(set(seeds).isdisjoint(TEST))
            for mode in LIMITS:
                log = read(ROOT / mode / g / "training.json.gz")
                self.assertEqual(log["original"], parent)
                self.assertEqual([x["seed"] for x in log["episodes"]], list(seeds))
                self.assertEqual(
                    log["episodes"][-1]["info"]["after"]["branches"],
                    parent["branches"] + len(seeds),
                )


class MatchedControls(unittest.TestCase):
    def test_interventions_group_identical_commands(self):
        from experiments.flight201_actions import replacements

        step = {
            m: dict(action=[a, 0, 0, 0])
            for m, a in zip(("fixed", "k1", "k2", "k3"), (0, 0.1, 0.1, 1e-8), strict=True)
        }
        self.assertEqual(replacements(step), {(0.1, 0, 0, 0): ["k1", "k2"]})

    def test_matched_histories(self):
        from benchmarks.flight201_same import replay

        rows, bills = replay((ROOT, TEST.start))
        self.assertEqual(len(rows), 4 * len(bills["fixed"]))
        self.assertEqual(len(bills["replay"]), len(bills["fixed"]))
        self.assertGreater(len(bills["replacement"]), 0)
