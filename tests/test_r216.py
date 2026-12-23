"""Mixture semantics, projection, pinned passes and controller isolation."""

import unittest
from unittest.mock import patch

import numpy as np
from test_stopped_value import STEP, chain, row

from experiments import flight215, flight216
from experiments.flight216_run import Audit, planner
from namp.abstraction import Projection
from namp.diffusion import diffuse
from namp.graph import DEAD, FAIL, GOAL
from namp.regression import coarse_to_fine
from namp.soft_policy import MixedModel, SoftPolicy, combine


def setup(rows):
    with patch("test_stopped_value.ReusingModel", MixedModel):
        p, g = chain(rows, mapped=True)
    g.policy = SoftPolicy(temperature=1)
    g.iteration = 0
    g.decay = 0.9
    return p, g


class SoftDiffusionTests(unittest.TestCase):
    def test_mask_stable_top_and_cooling(self):
        z = np.array([[0.1, 0.2, 0.1, -np.inf]])
        first = SoftPolicy(decay=0.5).weights(z, 0)
        third = SoftPolicy(decay=0.5).weights(z, 2)
        self.assertGreater(third[0, 1], first[0, 1])
        self.assertEqual(first[0, 3], 0)
        np.testing.assert_array_equal(SoftPolicy(top_k=1).weights(z, 0), [[0, 1, 0, 0]])
        self.assertEqual(SoftPolicy(top_k=2).weights(z, 0)[0, 2], 0)

    def test_witness_shares_and_stopped_mass(self):
        a, b = row(STEP), row(STEP)
        a.front[STEP, 1] = {7: 1}
        b.front[STEP, 1] = {8: 1}
        r = combine([a, b, row(DEAD)], [0.2, 0.3, 0.5], 0.9)
        self.assertEqual(r.front[STEP, 1], {7: 0.2, 8: 0.3})
        self.assertEqual(r.prob, {(STEP, 1): 0.5, (DEAD, 1): 0.5})
        self.assertAlmostEqual(r.coefficient[STEP], 0.45)

    def test_soft_forward_hard_backup_and_coarse_export(self):
        p, g = setup([[row(GOAL), row(FAIL), row(DEAD)]])
        z = diffuse(p, g)
        prob = 1 / (1 + np.exp(-1.8))
        self.assertAlmostEqual(z["events"][GOAL], prob)
        self.assertAlmostEqual(z["events"][FAIL], 1 - prob)
        self.assertEqual(z["events"][DEAD], 0)
        law = g.law_view(z["selected"])
        self.assertAlmostEqual(law.rows[0].prob[GOAL, 1], prob)
        coarse = Projection(law, (1,)).law(0, law.rows[0].prob)
        self.assertAlmostEqual(coarse[FAIL, 1], 1 - prob)
        coarse_to_fine(p, [g])
        self.assertAlmostEqual(g.read(0), 0.9)

    def test_pinned_and_all_dead(self):
        p, g = setup([[row(GOAL), row(FAIL)]])
        g.root_choice = 1
        self.assertEqual(diffuse(p, g)["events"][FAIL], 1)
        p, g = setup([[row(DEAD), row(DEAD)]])
        self.assertEqual(diffuse(p, g)["events"][DEAD], 1)
        self.assertEqual(g.read(0), -1)

    def test_all_arms_in_full_planner(self):
        self.assertEqual(flight216.SOURCE, flight215.ROOT / "negative")
        self.assertFalse(set(flight216.TEST) & set(flight215.TEST))
        for a in flight216.ARMS:
            p = planner(216203, "forward", a)
            self.assertIsInstance(p, Audit)
            self.assertEqual(p.c, flight215.config("negative"))
            self.assertTrue(p.filter_self_loops and p.prioritize_inherited and p.limit_by_span)
            self.assertEqual(p.stopped_value, -1)
            p.plan()
            trace = p.trace_rows[0]
            self.assertEqual(
                [r["free"] for r in trace], [True] * 3 + [False] * (len(trace) - 3)
            )
            for r in trace:
                self.assertAlmostEqual(sum(r["weights"]), 1)
                self.assertLess(r["error"], 1e-9)
                if a == "greedy" or not r["free"]:
                    self.assertEqual(max(r["weights"]), 1)
                if a == "top3":
                    self.assertLessEqual(np.count_nonzero(r["weights"]), 3)
