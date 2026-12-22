"""Causal gates, per-decision reset, matched starts and continued learning."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from benchmarks.flight202_cases import audit, expected
from experiments.flight201_run import observed, planner
from experiments.flight202 import MODES, ROOT, TEST, TRAIN, History, points, source, stopping
from experiments.flight202_run import check_complete, protocol
from experiments.hover180 import read
from namp import RegionPlanner, search
from namp.training import _summary


class Counting(TestCase):
    def test_repeated_and_distinct(self):
        a, b, c = (1, 0), (2, 0), (3, 0)
        cases = {
            "fine_first": [1, 1, 0, 1, 0, 1, 1],
            "consecutive": [0, 1, 0, 0, 0, 0, 1],
            "distinct2": [0, 0, 0, 1, 1, 1, 1],
            "distinct3": [0, 0, 0, 0, 0, 0, 1],
        }
        seq = [{a}, {a}, set(), {b}, set(), {a}, {c}]
        for mode, truth in cases.items():
            gate = History(mode)
            self.assertEqual([gate.update(x) for x in seq], truth)
            self.assertEqual(
                list(expected(mode, [[list(s)] for s in seq])), [0 if b else 3 for b in truth]
            )

    def test_aliases(self):
        p = SimpleNamespace(anchor_ids={(0, 2): 1, (0, -1): 0})
        self.assertEqual(
            points(p, [1, ("region", (0, 2)), ("region", (2, 3))]), {(0, 2), (2, 3)}
        )

    def test_fine_history_not_coarse(self):
        x, y = (1, 2), (3, 4)
        rows = [[[x], [y]], [[x], []], [[y]], [[]]]
        self.assertEqual(list(expected("distinct2", rows)), [3, 3, 0, 0])
        self.assertEqual(list(expected("consecutive", rows)), [3, 0, 0, 3])
        self.assertEqual(list(expected("k1", [[[], [x]], [[y]], [[], [], [], [y]]])), [1, 0, 3])

    def test_reset_on_all_planning_calls(self):
        fine = SimpleNamespace(source_exp=None)
        upper = SimpleNamespace(source_exp=(0,))
        p = SimpleNamespace(anchor_ids={(4,): 0, (5,): 1}, metrics=Counter())

        def plan(p, *, alternative_level):
            def request(level, *hits):
                return search.choose_direction(p, level, dict(anchors=hits))

            return request(fine, 0), request(upper, 1), request(fine, 0), request(fine, 1)

        original = search.choose_direction
        with (
            patch.object(RegionPlanner, "plan", plan),
            patch.object(search, "choose_direction", return_value=1),
        ):
            with stopping("distinct2"):
                for flag in (None, 0, None):
                    self.assertEqual(
                        RegionPlanner.plan(p, alternative_level=flag), (1, 1, 1, None)
                    )
                    self.assertFalse(hasattr(p, "current_evidence"))
        self.assertIs(search.choose_direction, original)
        self.assertEqual(p.metrics, dict(fine_stops=3, anchor_stops=3))


class Replay(TestCase):
    def test_replacement_actions_are_keyed_by_value(self):
        from benchmarks.flight202_same import replay

        rows, bills = replay((ROOT, TEST.start))
        self.assertTrue(bills["continuation"])
        self.assertEqual(len(rows), len(bills["fixed"]) * len(MODES))
        self.assertGreater(sum(r["changed"] for r in rows), 0)

    def test_cached_parent_and_live_plan(self):
        saved = read(ROOT / f"{TEST.start}.json.gz")[0]
        with protocol():
            for mode in MODES:
                p, digest = planner(ROOT, TEST.start, 0, mode)
                self.assertEqual(digest, saved["fixed"]["checkpoint"])
                with stopping(mode):
                    d, r = observed(p)
                ref = saved[mode]["log"][0]
                for k in ("q", "action", "contacts", "paths", "calls", "stops"):
                    np.testing.assert_equal(r[k], ref[k])
                self.assertEqual(audit(r, mode)["expansions"], len(d.credits))
                self.assertFalse(hasattr(p, "current_evidence"))

    def test_separate_bank_and_seeds(self):
        check_complete(ROOT)
        for group, seeds in TRAIN.items():
            parent = _summary(read(source(group)))
            self.assertTrue(set(seeds).isdisjoint(TEST))
            for mode in MODES:
                log = read(ROOT / mode / group / "training.json.gz")
                self.assertEqual(log["original"], parent)
                self.assertEqual(
                    log["episodes"][-1]["info"]["after"]["branches"],
                    parent["branches"] + len(seeds),
                )
