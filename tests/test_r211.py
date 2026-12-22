"""R211 execution preview, exact next-pass pinning, ranking and historical control."""

import unittest
from dataclasses import replace

import numpy as np

from benchmarks.flight211 import metrics, order, ranks
from experiments import flight211 as study
from experiments.flight197 import CONFIG, setup
from experiments.flight203 import Limited
from experiments.flight211_run import trace
from namp import RegionPlanner
from namp.candidate import select, shortlist
from namp.training import _identity


class Candidates(unittest.TestCase):
    def test_preview_including_continuous_action_takes_priority(self):
        actions = [(0,), (1,), (0.25,)]
        self.assertEqual(select(2, [1, 0], actions, [1, 1, 1], [0, 0, 0]), ((0.25,), "preview"))
        self.assertEqual(
            select(2, [1, 0], actions, [1, 1, 1], [0, 0, 1]), ((1,), "contributor")
        )
        self.assertEqual(select(2, [0], actions, [0, 1, 1], [0, 0, 1]), (None, None))
        self.assertEqual(select(2, [0, 1], actions, [1, 1, 0], [1, 1, 0]), (None, None))

    def test_configs_and_split(self):
        for arm in study.ARMS:
            c = study.config(arm)
            self.assertEqual(replace(c, root_extra_iterations=1), CONFIG)
        self.assertEqual(list(study.EXTRA.values()), [1, 1, 3, 6, 12])
        seeds = set()
        for g in study.GROUPS:
            cases = study.tasks(g)
            self.assertEqual(len(cases), 14)
            for task in study.TASKS:
                self.assertEqual(sum(t == task for _, t in cases), 2)
            seeds.update(s for s, _ in cases)
        self.assertEqual(len(seeds), 28)
        self.assertTrue(seeds.isdisjoint(study.TEST))

    def test_rank_mask_strict_lead_and_tie(self):
        s = dict(
            pre=[4.0, 3.0, 5.0] + [0.0] * 14,
            post=[1.0, 2.0, 6.0] + [0.0] * 14,
            mask=[1, 1, 0] + [1] * 14,
            inherited=[1] + [0] * 16,
        )
        m = ranks(s)
        self.assertEqual((m["changed"], m["strict"], m["displaced"]), (1, 1, 1))
        s["pre"], s["post"] = s["post"], [2.0, 2.0, 5.0] + [0.0] * 14
        m = ranks(s)
        self.assertEqual((m["changed"], m["strict"]), (1, 0))
        self.assertEqual(order([1, 0, 3], [0, 0, 0])[0], 2)

    def test_unmodified_control(self):
        p = setup(Limited(211201, "cross"), legacy_regions=False)
        q = study.make(211201, "cross", "control", RegionPlanner)
        self.assertEqual(_identity(p), _identity(q))
        for _ in range(2):
            p.boundary.env.begin()
            q.boundary.env.begin()
            a, b = p.plan(), q.plan()
            self.assertEqual(a.action, b.action)
            self.assertEqual(a.candidates, b.candidates)
            self.assertEqual([x["path"] for x in a.passes], [x["path"] for x in b.passes])
            self.assertEqual(p.boundary.env.calls, q.boundary.env.calls)
            p.execute(a)
            q.execute(b)

    def test_common_prefix_and_metered_target(self):
        traces = []
        for arm in study.ARMS:
            p = study.make(211201, "cross", arm, RegionPlanner)
            e = p.boundary.env
            e.begin()
            d = p.plan()
            before = e.calls
            row = trace(p, d, arm)
            self.assertEqual(before, e.calls)
            self.assertLessEqual(before, study.CAP)
            self.assertEqual(len(d.passes), 3 + len(row["requests"]))
            self.assertLessEqual(len(row["requests"]), study.EXTRA[arm])
            self.assertEqual(len(d.credits), sum(x["priors"] for x in d.passes))
            self.assertTrue(all(x["search"] for x in d.passes))
            self.assertEqual(e.steps, 0)
            self.assertEqual(shortlist(p, row["pre"])[0], order(row["pre"], row["mask"])[0])
            self.assertTrue(np.isfinite(row["post"]).all())
            traces.append(row)
        for t in traces:
            self.assertEqual(t["pre"], traces[0]["pre"])
        for t in traces[1:]:
            self.assertEqual(t["requests"], traces[-1]["requests"][: len(t["requests"])])
        self.assertTrue(
            any(k in ("preview", "contributor") for k, *_ in traces[-1]["requests"])
        )
        self.assertTrue(
            all(
                x == "inherited" and y == "local"
                for k, a, x, y in traces[-1]["requests"]
                if k in ("preview", "contributor")
            )
        )

    def test_audit_rejects_false_priority(self):
        row = dict(
            pre=[0] * 17,
            post=[0] * 17,
            mask=[1] * 17,
            inherited=[0] * 17,
            selected_source="local",
            left=0,
            cpu=0.1,
            calls=50,
            contacts=[[[0, False, 1, False]]] * 4,
            paths=[[]] * 4,
            requests=[["contributor", [0] * 4, "local", "local"]],
        )
        with self.assertRaises(AssertionError):
            metrics(row, "p1")
