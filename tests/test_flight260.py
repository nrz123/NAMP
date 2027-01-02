"""Frozen controller, grouping, paired accounting, inferential and archive invariants."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from benchmarks import flight256
from benchmarks.flight246 import Measured
from benchmarks.flight260 import ARMS, BATCHES, ORDERS, cases, design
from benchmarks.flight260_analysis import contrast, decision, event_values, matches
from benchmarks.flight260_archive import convert, names
from benchmarks.flight260_serial import reverse
from namp.successor_review import SuccessorReview


class Confirm(TestCase):
    def test_orders_and_streams(self):
        used = set()
        for b in BATCHES:
            data = design(b)
            self.assertEqual(len(data), 960)
            seeds = Counter(row[2] for row in data)
            self.assertEqual(len(seeds), 240)
            self.assertEqual(set(seeds.values()), {4})
            self.assertTrue(used.isdisjoint(seeds))
            used.update(seeds)
            for i in range(8):
                rows = list(cases(b, i))
                self.assertEqual(
                    Counter(row[4] for row in rows), {order: 20 for order in ORDERS}
                )
                self.assertTrue(all((s - 101) % 2 == i % 2 for _, _, s, _, _ in rows))
        self.assertEqual(len(used), 720)
        for i in (0, 1):
            subset = list(reverse(i))
            self.assertEqual(len(subset), 48)
            self.assertTrue(all(s in used and (s - 101) % 2 == i for _, _, s, _, _ in subset))

    def test_budget_and_version(self):
        _, cls, s, t, _ = next(cases("A", 0))
        env = cls(s, t)
        p = flight256.make(s, env, "R256", Measured)
        self.assertIs(p.updates_factory, SuccessorReview)
        self.assertEqual(
            (env.limit, p.c.depth, env.call_budget, env.cpu_budget), (16, 24, 8000, 3.0)
        )
        self.assertEqual(p.C.embed.in_features, 15)
        self.assertFalse(p.explore)

    def test_paired_events(self):
        data = []
        # Per seed: rescue one collision, replace one collision by a boundary,
        # lose one success, and keep one CPU cut; both budgets still count.
        for s in (1, 2):
            for i, (before, after) in enumerate(
                zip(
                    ("post", "post", "success", "cpu"),
                    ("success", "boundary", "limit", "cpu"),
                    strict=True,
                )
            ):
                rows = {
                    a: dict(
                        outcome=after if a == "R256" else before,
                        calls=(i + 1) * (1 if a == "R256" else 4),
                        max_cpu=0.2,
                        cpu=0.25 if a == "R256" else 0.5,
                    )
                    for a in ARMS
                }
                data.append((dict(batch="X", scope="z", seed=s), rows))
        rows = list(matches(data))
        self.assertEqual(Counter(r["gain"] for r in rows), {1: 4, -1: 4, 0: 8})
        checks = {r["metric"]: r for r in contrast("new", data) if r["reference"] == "D24"}
        self.assertEqual(checks["success"]["sign_p"], 1)
        self.assertEqual(checks["post"]["hi"], -50)
        self.assertEqual(checks["contact"]["delta"], -25)
        self.assertEqual(checks["seconds"]["delta"], -50)
        self.assertEqual(checks["n_calls"]["delta"], -75)
        self.assertTrue(decision(checks.values())["joint"])
        checks["success"]["lo"] = -1.0
        self.assertFalse(decision(checks.values())["joint"])
        self.assertTrue(event_values(rows_data("cpu"))[5])

    def test_cluster_is_independent_unit(self):
        xs = []
        for seed in range(2):
            for _ in range(4):
                xs.append(
                    (
                        dict(seed=seed, batch="A", scope="one"),
                        {
                            a: rows_data("success" if (a == "R256") == bool(seed) else "limit")
                            for a in ARMS
                        },
                    )
                )
        result = next(contrast("new", xs))
        np.testing.assert_equal(
            [result[k] for k in ("lo", "hi", "seeds", "n")], [-100, 100, 2, 8]
        )

    def test_archive_roundtrip(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for rel in names():
                file = root / "raw" / rel
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"header\nrow\n")
            convert("pack", root / "raw", root / "archive")
            convert("unpack", root / "out", root / "archive")
            self.assertEqual((root / "out/A/0.csv").read_bytes(), b"header\nrow\n")


def rows_data(outcome):
    return dict(outcome=outcome, calls=11, cpu=0.1, max_cpu=0.1)
