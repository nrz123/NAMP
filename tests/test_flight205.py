"""Nonterminal evidence, conservative negatives, matched controls and repeatability."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from benchmarks.flight205 import weights
from benchmarks.flight205_paths import clock
from experiments import flight204
from experiments.flight197 import setup
from experiments.flight203 import Limited
from experiments.flight205 import TEST, TRAIN, training_tasks
from experiments.flight205_fixed import examples
from experiments.flight205_run import GuardField, capture, eligible, lock_scales, prior
from experiments.hover180 import read
from namp.coordinates import FineFrame
from namp.training import _summary
from scenarios.flight203 import TASKS, Flight


class Evidence(TestCase):
    def setUp(self):
        self.env = Flight(TEST.start, "near")
        self.frame = FineFrame([0.1] * 12, [0] * 12)
        self.field = GuardField(self.frame, (), self.env.region_anchor)
        self.view = self.field.view((1,) * 12)
        self.field.start_queries()
        self.off = (1,) * 12
        self.root = (0, 0, 0, 0, 0, 5) + (0,) * 6
        self.src = (0, 0, 0, 7) + (0,) * 8
        self.target = (0, 0, 0, 4) + (0,) * 8
        self.graph = SimpleNamespace(offset=self.off, root=0, points=[self.root, self.target])

    def configure(self, data):
        self.view.configure("empirical_guard", self.graph, data)

    def test_terminal_veto_and_no_evidence(self):
        self.assertTrue(eligible([1, 0, 0]))
        self.assertFalse(eligible(None))
        self.assertFalse(eligible([0, 5, 0]))
        self.assertFalse(eligible([300, 0, 1]))
        self.assertFalse(eligible([0, 0, 1]))

    def test_no_evidence_leak_on_rebuild(self):
        safe = (self.src, 0)
        fail = ((0, 0, 0, 8) + (0,) * 8, -1)
        self.assertEqual(self.env.event(self.frame.physical(self.src)), 0)
        self.assertEqual(self.env.event(self.frame.physical(fail[0])), -1)
        for data, expected in [
            ([safe], None),
            ([fail, safe], -1),
            ([((0,) * 12, 0)], -1),
            ([safe], None),
        ]:
            self.configure(data)
            self.assertEqual(self.view.anchor(self.target), expected)
            self.assertEqual(self.view.gather([self.target])[0], expected or 0)
            self.assertEqual(self.field.view((0,) * 12).anchor(fail[0]), -1)
            self.assertEqual(self.target in self.view.opened, expected is None)

    def test_live_root_and_fixed_positive(self):
        self.configure([(self.src, 0)])
        self.assertIsNone(self.view.anchor(self.root))
        point = tuple(np.rint(self.env.goal / 0.2).astype(int).tolist()) + (0,) * 9
        self.assertEqual(self.view.anchor(point), 1)
        self.env.s[2] = 1.0
        self.configure([(self.src, 0)])
        self.assertEqual(self.view.anchor(self.root), -1)


class Protocol(TestCase):
    def test_seed_and_checkpoint_identity(self):
        self.assertFalse(set(TEST) & set(flight204.TEST))
        self.assertFalse(set(TEST) & set().union(*TRAIN.values()))
        for g in TRAIN:
            self.assertEqual(Counter(t for c, t in training_tasks(g)), dict.fromkeys(TASKS, 5))
            log = read(flight204.ROOT / g / "training.json.gz")
            self.assertEqual(
                log["episodes"][-1]["info"]["after"],
                _summary(read(flight204.ROOT / g / "learned.json.gz")),
            )
        w = weights()
        for i in [0, 1]:
            np.testing.assert_equal(w[:, i::2].sum(1), 32)

    def test_historical_blockers(self):
        data = examples()
        self.assertEqual(len(data), 127)
        self.assertEqual(
            sum(
                r["root_mask_match"] == "1" and r["root_mask_event"] == "-1"
                for r in data.values()
            ),
            70,
        )

    def test_lock_keeps_identical_reference(self):
        prior.preload()

        def new():
            return setup(Limited(TEST.start, "forward"), prior.Control)

        p = new()
        p.exclude = False
        p.rule = "center"
        q = prior.shadow(p)
        ref, original = capture(p)
        with lock_scales(ref["paths"]):
            trial, copied = capture(q)
        self.assertEqual(original, copied)
        for k in ("v", "calls", "contacts", "action", "q"):
            np.testing.assert_equal(ref[k], trial[k])

    def test_clock_stops_on_mismatch(self):
        e = SimpleNamespace(
            s=np.array([1.0, 0, 0, 0, 0, 0, 0, 0, 0]),
            limit=6,
            wind=np.zeros((6, 3)),
            transition=lambda s, a: s + np.array([a] + [0] * 8),
            event=lambda s: 0,
        )
        path = dict(
            exp=[[0] * 9, [1] + [0] * 8],
            root=[1] + [0] * 8,
            modal=[([i] + [0] * 8, 0, 1, 1, False) for i in (2, 7, 4)],
        )
        times = list(clock(e, FineFrame([1] * 9, [0] * 9), path))
        self.assertEqual([(t["duration"], t["matched"]) for t in times], [(2, 1), (2, 0)])

    def test_ordered_trace_includes_stays_and_wind(self):
        from benchmarks.flight205_ordered import inspect_pair

        frame = FineFrame([1.0] * 12, [0.0] * 12)

        def at(x):
            return [x] + [0] * 11

        path = dict(
            exp=[at(0), [1] * 12], root=at(1), modal=[(at(i), 0, 1, 1, False) for i in (2, 3)]
        )
        fine = dict(root=at(1), modal=[(at(i), 0, 1, 1, False) for i in (2, 3, 4)])
        e = SimpleNamespace(
            limit=5,
            wind=np.zeros((5, 3)),
            event=lambda s: 0,
            transition=lambda s, a: s + np.array(at(a)),
        )
        for first, expected in [(2, 1), (3, 0)]:
            states = [np.asarray(at(i), dtype=float) for i in (first, 3, 4)]
            _, row, times = next(inspect_pair(e, frame, fine, states, {"root": path}))
            self.assertEqual(times[0]["duration"], 2)
            self.assertEqual(row["continues"], 1)
            self.assertEqual(row["extra_confirmed"], expected)
            self.assertEqual(row["confirmed_time"], expected * 2)
