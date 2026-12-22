"""R207: timing is defined by a pre-decision fine probe, independent of the result."""

from collections import Counter
from unittest import TestCase

import numpy as np

from benchmarks.flight207_cases import audit, effect, outcome, stage
from benchmarks.flight207_distance import by_start, coverage
from experiments import flight206
from experiments.flight200_pairs import intervention
from experiments.flight207 import ROOT, TEST, TRAIN, training_tasks
from experiments.flight207_extra import population, remaining
from experiments.flight207_menu import STRATA, sample, winds
from experiments.flight207_pairs import stratum
from experiments.flight207_run import planner, preload
from experiments.flight207_shadow import PrivateNodes, copies
from experiments.hover180 import read
from namp.puct import PUCT
from scenarios.flight203 import TASKS, Flight


class Protocol(TestCase):
    def test_seeds_and_wind(self):
        self.assertTrue(set(TEST).isdisjoint(flight206.TEST))
        self.assertTrue(set(TEST).isdisjoint(set().union(*TRAIN.values())))
        self.assertTrue(set(TRAIN["a"]).isdisjoint(TRAIN["b"]))
        for g in TRAIN:
            self.assertEqual(Counter(t for _, t in training_tasks(g)), dict.fromkeys(TASKS, 5))
        wind = [k for c in TEST for t in TASKS for i in range(16) for k in winds(c, t, i)]
        self.assertEqual(len(set(wind)), len(wind))

    def test_menu_selection(self):
        labels = {(c, t): list(STRATA) for c in TEST for t in TASKS}
        trials = sample(labels)
        self.assertEqual(len(trials), 96)
        self.assertEqual(len({(c, k) for c, _, _, k in trials}), 96)
        self.assertEqual(set(Counter((c % 2, k) for c, _, _, k in trials).values()), {16})
        self.assertEqual(trials, sample(labels))

    def test_strata(self):
        def contact(fine, upper=False, root=False):
            return dict(
                contacts=[[(int(fine), False, 0, False), (int(upper), root, 1, False)]],
                exact=False,
                centers=False,
            )

        self.assertEqual(stratum(contact(False, True), contact(False)), "coarse")
        self.assertEqual(stratum(contact(False, True, True), contact(False)), "neither")
        self.assertEqual(stratum(contact(True), contact(False)), "internal")
        self.assertEqual(stratum(contact(False, True), contact(True)), "hit")
        self.assertEqual(stage(False, False, False), "before")
        self.assertEqual(stage(True, False, False), "first")
        self.assertEqual(stage(True, True, True), "kept")
        self.assertEqual(stage(False, True, True), "lost")
        self.assertEqual(stage(True, True, False), "regained")

    def test_decision_tie_early_failure_and_velocity(self):
        e = Flight(TEST.start, "forward")
        s = e.s.copy()
        toward = s.copy()
        toward[:3] = e.goal
        toward[6:9] += e.goal
        fail = s.copy()
        fail[2] = 1.0
        fail[:2] = e.goal[:2]
        x = outcome(e, 0, [s, toward], 1)
        y = outcome(e, 0, [s, fail], -1)
        ref = dict(v=[0] * 3, q=[0] * 17, action=[0] * 4)
        z = effect(ref, ref, x, y)
        self.assertEqual([z[k] for k in ("safe4", "closer", "farther")], [0, 0, 0])
        self.assertEqual([z[k] for k in ("better", "win", "avoided", "faster")], [1, 1, 1, 1])
        extra = effect(dict(ref, v=[0] * 4), ref, x, x)
        self.assertEqual(extra["value_changed"], 1)
        self.assertEqual(extra["command"], 0)
        ties = effect(ref, ref, x, x)
        self.assertEqual(sum(ties[k] for k in ("better", "worse", "closer", "farther")), 0)

    def test_deferred_node_copy(self):
        parent = {"a": PUCT.empty(5)}
        parent["a"].restored = True
        nodes = PrivateNodes(parent)
        self.assertIn("a", nodes)
        nodes["a"].restored = False
        self.assertTrue(parent["a"].restored)
        self.assertFalse(nodes["a"].restored)
        nodes["b"] = PUCT.empty(5)
        self.assertNotIn("b", parent)

    def test_matched_probes(self):
        preload()
        p, digest = planner(ROOT, TEST.start, "near", "pre_full")
        log = read(flight206.ROOT / "a" / "training.json.gz")
        self.assertEqual(digest, log["episodes"][-1]["info"]["after"]["state_sha256"])
        state = p.boundary.env.s.copy()
        for arm in ("off", "zero"):
            ref, y = intervention(p, arm)
            with copies():
                r, z = intervention(p, arm)
            for k in ref:
                if k != "cpu":
                    np.testing.assert_equal(r[k], ref[k])
            np.testing.assert_equal(z, y)
        self.assertEqual(p.boundary.env.steps, 0)
        np.testing.assert_equal(p.boundary.env.s, state)

    def test_population_includes_delayed_first_only_and_all_coarse(self):
        labels = {(c, t): ["coarse", "hit", "coarse", "hit"] for c in TEST for t in TASKS}
        labels[TEST.start, "near"] = ["hit", "neither", "hit"]
        expected = {
            (c, t, i, k)
            for (c, t), seq in labels.items()
            if seq[0] != "hit"
            for i, k in enumerate(seq[:3])
        }
        extra = remaining(labels)
        self.assertEqual(len(population(labels)), len(expected))
        self.assertEqual(set(population(labels)), expected)
        self.assertEqual(set(extra), expected - set(sample(labels)))

    def test_archived_flight_and_episode_counts(self):
        c = TEST.start
        tasks = read(ROOT / "trials" / f"{c}.json.gz")
        timing = []
        values = {}
        for t, bank in tasks.items():
            f = bank["full"]
            states = [Flight(c, t).s] + [np.asarray(r["state"]) for r in f["log"]]
            clocks, comparisons, bills = audit(c, t, bank, states)
            self.assertEqual(len(clocks), len(f["log"]))
            self.assertGreaterEqual(bills["decisions"], len(clocks) * 3)
            timing.extend({k: str(v) for k, v in x.items()} for x in clocks)
            for x in comparisons:
                if x["control"] == "zero" and x["group"] == "coarse":
                    values[str(c), t, str(x["step"])] = x
        d = coverage(timing, values)
        self.assertEqual(d[0]["contacts"], sum(a["contacts"] for a in d[1:5]))
        self.assertEqual(d[0]["contacts"], d[5]["contacts"] + d[10]["contacts"])
        self.assertEqual(by_start(timing)[0]["coarse_before"], d[5]["flights_with_contact"])
