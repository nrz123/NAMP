"""Signed value identity, provenance, conflict scheduling and frozen flight controls."""

import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np

from experiments import flight211, flight212
from namp import RegionField, RegionPlanner, StateDomain
from namp.coordinates import FineFrame
from namp.graph import FAIL, GOAL
from namp.signed import ZERO, Signed, weight
from namp.training import _identity


def fixture(mode):
    f = RegionField(FineFrame((1.0, 1.0), (0.0, 0.0)), domain=StateDomain((None, None)))
    f.signed = Signed(mode)
    fine = f.view((0, 0))
    parent = f.view((1, 1))

    def push(v, positive, n):
        row = SimpleNamespace(
            rewards={},
            cost=0.0,
            coefficient={GOAL: positive, FAIL: n},
            prob={(GOAL, 1): positive, (FAIL, 1): n},
            inferred=False,
        )
        graph = SimpleNamespace(regions=v, points=[(0, 0)], dead=lambda i: False)
        f.signed.update(graph, 0, row, positive - n, 0.0, 0.5)

    return f, fine, parent, push


class SignedValues(unittest.TestCase):
    def test_equal_anchors_are_not_unassigned(self):
        f, child, parent, push = fixture("split")
        push(parent, 0.5, 0.5)
        k = (0, 0)
        self.assertEqual(child[k], 0)
        self.assertEqual(child.provenance(k), "inherited")
        self.assertEqual(f.signed.read(child, k, child.lookup(k)), (0.25, 0.25, 0, 0.25))
        f.signed.begin(f.revision)
        self.assertEqual(f.signed.read(child, k, child.lookup(k)), (0.25, 0.25, 0, 0))
        self.assertEqual(f.signed.read(child, (99, 99), None), ZERO)

    def test_opposed_signs_do_not_hide_local_success_or_failure(self):
        for s in (-1, 1):
            for mode in ("scalar", "split", "local", "retry", "evidence"):
                f, v, w, push = fixture(mode)
                push(w, (1 - s) / 2, (1 + s) / 2)
                push(v, 0.5 + 0.125 * s, 0.5 - 0.125 * s)
                want = {"local": 0.25, "evidence": 0.0625}.get(mode, -0.125)
                self.assertAlmostEqual(v[(0, 0)], s * want)
                self.assertEqual(f.signed.counts["opposed"], 1)
                self.assertEqual(f.signed.counts["parent_flip"], int(s > 0 and want < 0))

    def test_repeated_law_is_not_new_evidence(self):
        f, v, w, push = fixture("evidence")
        for _ in range(4):
            push(w, 1, 0)
            push(v, 0, 1)
        self.assertEqual(len(f.signed.support[(v.width, (0, 0))]), 1)
        self.assertEqual(weight("evidence", 0.5, False, 1), 0.25)
        self.assertEqual(weight("local", 0.5, False, 5), 0.5)
        self.assertEqual(weight("evidence", 0.5, True, 0), 0.5)

    def test_retry_conflict_once_and_obey_failure_mask(self):
        f, v, _, push = fixture("retry")
        push(v, 0.7, 0.3)
        p = SimpleNamespace(
            root_predictions={(1,): 1, (2,): 2},
            boundary=SimpleNamespace(
                event=lambda x: -1 if x == 1 else 0, point=lambda x: (0, 0)
            ),
        )
        g = SimpleNamespace(
            regions=v,
            root=0,
            rows=[[SimpleNamespace(action=(1,)), SimpleNamespace(action=(2,))]],
        )
        self.assertEqual(f.signed.retry(p, g, 0, [0, 1], Counter()), (2,))
        self.assertIsNone(f.signed.retry(p, g, 0, [0, 1], Counter()))

    def test_same_config_and_distinct_seeds(self):
        for arm in flight212.ARMS:
            self.assertEqual(flight212.config(arm), flight211.config("p3"))
        values = [c for g in flight212.GROUPS for c, _ in flight212.tasks(g)]
        self.assertEqual(len(set(values)), 28)
        self.assertTrue(set(values).isdisjoint(flight212.TEST))

    def test_exact_scalar_and_split_match_r211(self):
        p = flight211.make(212201, "forward", "p3", RegionPlanner)
        forks = [
            flight212.make(212201, "forward", arm, flight212.Frozen)
            for arm in ("scalar", "split")
        ]
        for _ in range(3):
            p.boundary.env.begin()
            d = p.plan()
            for f in forks:
                self.assertEqual(_identity(f), _identity(p))
                f.boundary.env.begin()
                z = f.plan()
                self.assertEqual(d.candidates, z.candidates)
                self.assertEqual(d.action, z.action)
                self.assertEqual(p.boundary.env.calls, f.boundary.env.calls)
                a, b, c, t = np.asarray(f.root_parts).T
                self.assertTrue(np.all(t <= a + 1e-10))
                self.assertEqual(len(a), 18)
                f.execute(z)
            p.execute(d)


class Audit(unittest.TestCase):
    def test_scored_action_and_tag_must_match(self):
        from benchmarks.flight212 import channels

        step = dict(
            parts=[[0.4, 0.6, 0.0, 0.4], [1.0, 0.0, 0.0, 0.0]] + [[0, 0, 0, 0]] * 16,
            post=[-0.2, 1.0] + [0.0] * 15,
            mask=[1] * 17,
            executed_score=0.0,
            selected_source="unknown",
            coarse=True,
            fine=False,
            moved=True,
            contacts=[[], [], []],
            requests=[],
            audit={},
        )
        r = channels(step, "split")
        self.assertEqual(
            (r["tagged"], r["any_pos"], r["tag_pos"], r["tag_block"]), (1, 1, 0, 1)
        )
        step["parts"][0] = [0.5, 0.1, 0.0, 0.3]
        r = channels(step, "split")
        self.assertEqual((r["tag_block"], r["score_block"], r["tag_pos"]), (0, 1, 0))
        step["post"][0] = 0.2
        r = channels(step, "split")
        self.assertEqual((r["tag_pos"], r["executed_tag_pos"], r["tag_pivotal"]), (1, 0, 1))
        step["fine"] = True
        r = channels(step, "split")
        self.assertEqual((r["tag_pos"], r["all_tag_pos"]), (0, 1))
