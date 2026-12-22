"""R203. Preserve physical conditions, isolate learning, and check matched replay."""

from unittest import TestCase

import numpy as np

from benchmarks.flight202_cases import audit
from benchmarks.flight203 import weights
from benchmarks.flight203_cases import feasible, rescue
from experiments.flight201_run import observed
from experiments.flight202 import TEST as PRIOR_TEST
from experiments.flight202 import TRAIN as PRIOR_TRAIN
from experiments.flight202 import stopping
from experiments.flight203 import ROOT, imported
from experiments.flight203_feasible import TEST, TRAIN, feedback, training_tasks
from experiments.flight203_pairs import sample, single
from experiments.flight203_run import ARMS, mode, planner
from experiments.hover180 import read
from namp.training import _summary
from scenarios.flight197 import Flight as Original
from scenarios.flight203 import TASKS, Flight


class Start(TestCase):
    def test_same_dynamics_controls_and_wind(self):
        signs = []
        for c in TEST:
            old = Original(c, 3.6)
            for task in TASKS:
                e = Flight(c, task)
                np.testing.assert_equal(e.wind, old.wind)
                np.testing.assert_equal(e.actions, old.actions)
                np.testing.assert_equal(e.s[:6], old.s[:6])
                if task in ("near", "middle", "forward", "farther"):
                    np.testing.assert_equal(e.s, old.s)
                elif task == "still":
                    self.assertFalse(e.s[6:].any())
                elif task == "cross":
                    self.assertEqual(e.s[6:9] @ e.goal, 0)
                    self.assertAlmostEqual(np.linalg.norm(e.s[6:9]), 1.6)
                    signs.append(np.sign(np.cross(e.goal, e.s[6:9])[2]))
                else:
                    self.assertAlmostEqual(e.s[6:9] @ e.goal, -1.6 * 3.6)
                self.assertEqual(e.waypoint_reward(e.s), 0.0)
        self.assertEqual(sum(signs), 0)

    def test_goal_and_safety(self):
        e = Flight(TEST.start, "farther")
        s = e.s.copy()
        s[:3] = e.goal
        self.assertEqual(e.event(s), 1)
        s[3] = 0.8
        self.assertEqual(e.event(s), -1)

    def test_feedback_blind_to_future(self):
        for task in TASKS:
            e = Flight(TEST.start, task)
            a = feedback(e)
            e.resample_future(8133)
            np.testing.assert_equal(a, feedback(e))
            self.assertEqual(feasible(TEST.start, task)["continuous"], 1)
            bad = e.s.copy()
            bad[2] = 1.0
            self.assertEqual(rescue(e, [e.s, bad], 8), 0)

    def test_seed_blocks_and_choices(self):
        w = weights()
        for i in (0, 1):
            self.assertTrue(np.all(w[:, i::2].sum(axis=1) == 32))
        d = {(c, t): [1, 2] for c in TEST for t in TASKS}
        menu = sample(d)
        self.assertEqual(len(menu), 32)
        self.assertEqual(len({c for c, _, _ in menu}), 32)
        self.assertEqual(menu, sample(d))


class Replay(TestCase):
    def test_separate_seed_sets_and_counters(self):
        old = set(PRIOR_TEST).union(*PRIOR_TRAIN.values())
        self.assertFalse(old.intersection(set(TEST).union(*TRAIN.values())))
        self.assertFalse(set(TEST).intersection(set().union(*TRAIN.values())))
        for g in TRAIN:
            seq = training_tasks(g)
            self.assertTrue(all(sum(t == k for _, t in seq) == 5 for k in TASKS))
            parent, previous = imported(g)
            first = _summary(parent)
            for key in ("c_sha256", "tree_sha256", "branches", "visits"):
                self.assertEqual(first[key], previous[key])
            log = read(ROOT / g / "training.json.gz")["episodes"]
            self.assertEqual(log[0]["info"]["before"], first)
            self.assertEqual(len(log), 35)
            self.assertEqual([(r["seed"], r["task"]) for r in log], seq)
            self.assertEqual(
                _summary(read(ROOT / g / "learned.json.gz")), log[-1]["info"]["after"]
            )

    def test_live_plans_and_paired_fine(self):
        c = 203206
        task = "farther"
        data = read(ROOT / "trials" / f"{c}.json.gz")[task]
        for arm in ARMS:
            p, digest = planner(ROOT, c, task, arm)
            self.assertEqual(digest, data[arm]["checkpoint"])
            if arm == "post":
                alt, _ = single(p)
                for key in ("action", "q", "calls", "v", "contacts"):
                    np.testing.assert_equal(alt[key], data["fine"]["log"][0][key])
            with stopping(mode(arm)):
                d, r = observed(p)
            ref = data[arm]["log"][0]
            for key in ("action", "q", "calls", "v", "paths", "hits", "contacts", "stops"):
                np.testing.assert_equal(r[key], ref[key])
            self.assertEqual(audit(r, mode(arm))["expansions"], len(d.credits))
