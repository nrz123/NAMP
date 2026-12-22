"""R208. Coverage, temporal scope, independent cohorts, replay and paired estimates."""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks.flight208_cases import differences, gate_counts, top_set
from benchmarks.flight208_prefix import handover
from benchmarks.flight208_stats import draws, intervals
from experiments.flight197 import setup
from experiments.flight201_run import observed
from experiments.flight203 import Limited
from experiments.flight207_shadow import shadow
from experiments.flight208 import TEST, TRAIN, training_tasks
from experiments.flight208_probe import Probe, eligible
from experiments.flight208_run import CONFIRM, FineGate, rule
from namp import search
from namp.graph import GOAL
from scenarios.flight203 import TASKS, Flight


class Protocol(unittest.TestCase):
    def test_disjoint(self):
        cases = [set(TEST), set(CONFIRM), *(set(x) for x in TRAIN.values())]
        self.assertEqual(sum(map(len, cases)), len(set.union(*cases)))
        for g in TRAIN:
            self.assertEqual(Counter(t for _, t in training_tasks(g)), dict.fromkeys(TASKS, 5))
        for split, seeds in [("screen", TEST), ("confirm", CONFIRM)]:
            w = draws(split)
            for group in [0, 1]:
                np.testing.assert_equal(w[:, group::2].sum(1), len(seeds) // 2)
            result = intervals(split, [(c, [z]) for c in seeds for z in [0, 1]], ("d",))
            self.assertEqual(set(result.values()), {0.5})

    def test_coordinates_are_unique_per_pass_and_last_level_never_stops(self):
        x, y = [1] * 12, [1] * 11 + [2]
        self.assertFalse(eligible(dict(hits=[[[x], [x], [], [y]], [[y], [], [], []]])))
        self.assertTrue(eligible(dict(hits=[[[x], [x], [y], []]])))

    def test_same_position_distinct_full_states(self):
        x = (0,) * 12
        for i in range(12):
            y = x[:i] + (1,) + x[i + 1 :]
            self.assertEqual(differences({x, y}), tuple(i // 3 == k for k in range(4)))

    def test_ties_have_overlapping_winners(self):
        self.assertEqual(top_set([0, 1, 1 - 1e-10]), {1, 2})
        self.assertFalse(top_set([1, 1, 0]).isdisjoint(top_set([0, 1, 1])))
        self.assertTrue(top_set([1, 0, 0]).isdisjoint(top_set([0, 1, 1])))

    def test_loss_and_probability(self):
        for mode, expected in [
            ("resume", [1, 1, 0, 1]),
            ("latch", [1, 1, 1, 1]),
            ("streak", [0, 1, 0, 0]),
            ("prob", [0, 1, 0, 1]),
        ]:
            gate = FineGate(mode)
            self.assertEqual([gate.check(x) for x in [0.4, 0.5, 0, 1]], expected)

    def test_latch_and_streak_lifetimes(self):
        env = SimpleNamespace(steps=0)
        p = SimpleNamespace(boundary=SimpleNamespace(env=env), metrics=Counter())

        def ask(mass):
            return search.choose_direction(
                p, SimpleNamespace(source_exp=None), {"events": {GOAL: mass}}
            )

        with patch.object(search, "choose_direction", return_value="go"):
            with rule("streak"):
                self.assertEqual(ask(1), "go")
                self.assertIsNone(ask(1))
                env.steps += 1
                self.assertEqual(ask(1), "go")
            with rule("latch"):
                self.assertIsNone(ask(1))
                env.steps += 1
                self.assertIsNone(ask(0))
            with rule("latch"):
                self.assertEqual(ask(0), "go")
            with rule("resume"):
                self.assertIsNone(ask(1))
                self.assertEqual(ask(0), "go")

    def test_identical_neutral_prefixes(self):
        e = Flight(CONFIRM.start, "reverse")
        log = []
        for _ in range(8):
            action = np.zeros(4)
            log.append(
                dict(action=action, state=e.step(action), contacts=[], probe=dict(hit=False))
            )
        rows = list(handover(CONFIRM.start, "reverse", dict(log=log)))
        self.assertEqual(len(rows), 9)
        for r in rows:
            self.assertEqual(r["event"], r["neutral_event"])

    def test_probe_does_not_change_real_decision(self):
        p = setup(Limited(TEST.start, "near"))
        base = shadow(p)
        probe = Probe()
        for _ in range(2):
            d, r = probe.step(p)
            other, v = observed(base)
            for k in v:
                if k != "cpu":
                    np.testing.assert_equal(r[k], v[k])
            self.assertEqual(eligible(r), "k2" in r["probe"]["trials"])
            self.assertEqual(gate_counts([r], "full")["stops"], 0)
            self.assertEqual(p.execute(d), base.execute(other))
            np.testing.assert_equal(p.boundary.env.s, base.boundary.env.s)


if __name__ == "__main__":
    unittest.main()
