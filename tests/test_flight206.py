"""Regression cases for loss of motion, held controls, accounting and isolation."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from benchmarks.flight204_motion import compress
from benchmarks.flight206_paths import simulate
from benchmarks.flight206_probe import LOW, projected, synthetic
from experiments import flight205
from experiments.flight206 import TEST, TRAIN, training_tasks
from experiments.flight206_run import ARMS, cap, intervention, recover
from namp import planner
from namp.coordinates import FineFrame
from scenarios.flight203 import TASKS


class Laws(TestCase):
    def test_return_sequence(self):
        # Shift the origin by one fine unit for the project's half-up projection.
        trace = [projected((x - 1,) + LOW[1:]) for x in (0, 1, 0, 1, 2)]
        self.assertEqual([x[0] for x in trace], [0, 0, 0, 0, 1])
        self.assertEqual(compress(trace), [(4, (1,) + LOW[1:])])

    def test_shared_slots(self):
        data = {(x["case"], x["cap"]): x for x in synthetic()}
        for k, n in [(4, 5), (8, 9), (12, 12)]:
            for case in ("single", "recovered"):
                r = data[case, k]
                self.assertEqual(r["predictions"], n)
                self.assertEqual(r["inserted"] + r["restored"], k)
                self.assertEqual(r["modeled"], k)
            self.assertEqual(data["stay", k]["predictions"], 1)
            self.assertEqual(data["no_donor", k]["predictions"], 0)

    def test_no_persistent_change(self):
        original = planner.abstract_model
        for arm in ARMS:
            with intervention(arm):
                self.assertIs(planner.abstract_model, recover if "restore" in arm else original)
            self.assertIs(planner.abstract_model, original)
        self.assertEqual(list(map(cap, ARMS)), [4, 4, 0, 4, 4, 8, 8, 12, 12])

    def test_streams(self):
        self.assertTrue(set(TEST).isdisjoint(flight205.TEST))
        self.assertTrue(set(TEST).isdisjoint(set().union(*TRAIN.values())))
        self.assertTrue(set(TRAIN["a"]).isdisjoint(TRAIN["b"]))
        for g in TRAIN:
            self.assertEqual(Counter(t for _, t in training_tasks(g)), dict.fromkeys(TASKS, 5))


class CommonClock(TestCase):
    def test_projection_and_event(self):
        e = SimpleNamespace(
            s=np.zeros(12),
            goal=np.array([-1.0, 0, 0]),
            wind=np.zeros((4, 3)),
            transition=lambda s, a: s + a,
            event=lambda s: 0,
            limit=4,
        )
        frame = FineFrame([1.0] * 12, LOW)
        a = np.array([-0.28, 0, 0, 0.32] + [0] * 8)

        def one(dst, ev=0):
            p = dict(exp=[LOW], root=LOW, modal=[(dst, ev, 1.0, a, False)])
            return next(simulate(e, frame, p))

        self.assertEqual(one([-1] + [0] * 11)[1:4], (2, 0, (False, True, True)))
        self.assertEqual(one([-1, 1] + [0] * 10)[3], (False, False, True))
        self.assertEqual(one([-1, 0, 0, 1] + [0] * 8, 1)[3], (False, False, False))
        self.assertAlmostEqual(one([-1] + [0] * 11)[6], 0.56)
        e.limit = 1
        self.assertEqual(one([-1] + [0] * 11)[3], (False, False, False))


class FlightReplay(TestCase):
    def test_restored_action_from_checkpoint(self):
        from experiments.flight206 import ROOT
        from experiments.flight206_run import capture, preload
        from experiments.flight206_run import planner as make
        from experiments.hover180 import read
        from namp.training import _encode

        preload()
        c, t = 206202, "reverse"
        g = read(ROOT / "trials" / f"{c}.json.gz")[t]
        for arm in ("base4", "restore4"):
            p, digest = make(ROOT, c, t, arm)
            self.assertEqual(digest, g[arm]["checkpoint"])
            with intervention(arm):
                first, paths = capture(p)
            for key in ("q", "v", "action", "calls", "contacts", "paths"):
                np.testing.assert_equal(first[key], g[arm]["log"][0][key])
            self.assertEqual(_encode(paths), _encode(g[arm]["initial"]))
        a = g["restore4"]["log"][0]
        self.assertEqual(a["recoveries"], 3)
        self.assertNotEqual(a["action"], g["base4"]["log"][0]["action"])
