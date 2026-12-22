"""Isolation, action replacement, sampling and startup continuity in R200."""

import unittest
from types import SimpleNamespace

import numpy as np

from benchmarks.flight200_metrics import transitions
from experiments.flight197_run import measure
from experiments.flight200 import ROOT, TEST, TRAIN, source
from experiments.flight200_actions import group, sample
from experiments.flight200_pairs import alternative, first_goal, intervention, shadow
from experiments.flight200_run import no_writes, plan, planner
from experiments.hover180 import read
from namp.coordinates import FineFrame
from namp.feedback import fork
from namp.mapped import MappedField
from namp.training import _summary


class Controls(unittest.TestCase):
    def test_only_new_coarse_writes(self):
        field = MappedField(
            FineFrame([1], [0]), (), lambda x: 1 if x[0] == 8 else None, legacy_regions=True
        )
        field.start_queries()
        a = field.view((0,))
        b = field.view((1,))
        b.update_region((0,), 0.4, 0)
        with no_writes(SimpleNamespace(regions=field)) as log:
            b.update_region((0,), 0.75, 0)
            self.assertEqual(a.lookup((0,)).value, 0.4)
            self.assertEqual(b.anchor((4,)), 1)
            a.update_region((0,), 0.25, 0)
            self.assertEqual(a.lookup((0,)).value, 0.25)
        self.assertEqual(log, [0.75])
        b.update_region((0,), 0.5, 0)
        self.assertEqual(a.lookup((0,)).value, 0.5)

    def test_symmetric_guard_preserves_anchor_and_coarse_write(self):
        field = MappedField(
            FineFrame([1], [0]), (), lambda x: 1 if x[0] == 8 else None, legacy_regions=True
        )
        field.start_queries()
        a, b = field.view((0,)), field.view((1,))
        with no_writes(SimpleNamespace(regions=field), fine=True) as blocked:
            b.update_region((0,), 0.6, 0)
            a.update_region((0,), 0.8, 0)
            self.assertEqual(a.lookup((0,)).value, 0.6)
            self.assertEqual(a.anchor((8,)), 1)
        self.assertEqual(blocked, [0.8])

    def test_same_history(self):
        p, _ = planner(ROOT, TEST.start, 2, "post")
        d, _ = measure(p, "post")
        p.execute(d)
        ref = fork(p)
        copy = shadow(p)
        self.assertIsNot(copy.tree, p.tree)
        self.assertIsNot(copy.regions, p.regions)
        np.testing.assert_array_equal(copy.boundary.env.s, p.boundary.env.s)
        trial, _ = intervention(p, "off")
        _, control = plan(ref, "off")
        _, full = measure(p, "post")
        _, clone = plan(copy)
        self.assertEqual(full["contacts"][0], trial["contacts"][0])
        for key in ("action", "q", "v", "calls", "contacts"):
            np.testing.assert_array_equal(full[key], clone[key])
            np.testing.assert_array_equal(control[key], trial[key])

    def test_same_action_replays_suffix(self):
        p, _ = planner(ROOT, TEST.start, 0, "pre")
        e = p.boundary.env
        d, _ = plan(p)
        r = alternative(p, d.action)
        self.assertEqual(e.steps, 0)
        p.execute(d)
        for act, _, _ in r["log"]:
            d, _ = plan(p)
            np.testing.assert_array_equal(d.action, act)
            p.execute(d)
        self.assertEqual(r["event"], e.event(e.s))
        np.testing.assert_array_equal(e.s, r["end"])

    def test_transfer(self):
        for g, seq in TRAIN.items():
            parent = read(source(g))
            child = read(ROOT / "center" / g / "learned.json.gz")
            before, after = map(_summary, (parent, child))
            self.assertFalse(set(seq).intersection(TEST))
            self.assertEqual(parent["identity"], child["identity"])
            self.assertEqual(after["branches"] - before["branches"], len(seq))
            for k in ("visits", "c_updates"):
                self.assertGreater(after[k], before[k])

    def test_nonroot_choice(self):
        zero = dict(goal=None)
        a, b, c = (
            dict(goal=(prob, [1] * depth)) for prob, depth in ((1, 4), (0.2, 2), (0.3, 2))
        )
        picked = first_goal([[zero, a, b], [zero, c]])
        self.assertEqual(picked, dict(iteration=1, level=1, path=c))

    def test_sampling_and_timing(self):
        seq = [(0, 0), (0, 1), (1, 1), (0, 1), (1, 0)]
        episode = {(1, 1): dict(log=[dict(fine=f, moved=m) for f, m in seq])}
        picked = sample(episode)
        self.assertEqual(picked[1, 1, 1], "all_coarse")
        self.assertEqual(picked[1, 1, 2], "next_fine")
        self.assertEqual(picked[1, 1, 3], "all_coarse")
        rows = [
            dict(
                seed=1,
                distance=1.2,
                arm="post",
                step=i + 1,
                fine=f,
                stage=group(f, m),
                gap_m=2.0,
                result=0,
                change=m,
                pos_change=m,
                distance_action=1,
                pos_distance_action=1,
                gap=0,
                pos_gap=0,
            )
            for i, (f, m) in enumerate(seq)
        ]
        links = list(transitions(rows))
        by_kind = {x["kind"]: x for x in links}
        self.assertEqual(len(links), 5)
        rev = by_kind.pop("reverse")
        self.assertEqual(
            (rev["step"], rev["contact"], rev["before"], rev["after"]), (3, 4, "both", "coarse")
        )
        self.assertEqual(
            set(by_kind), {"first_contact", "last_coarse", "next_fine", "adjacent_both"}
        )
        self.assertTrue(
            all(
                x["step"] == 2 and x["contact"] == 3 and x["lost_again"]
                for x in by_kind.values()
            )
        )
