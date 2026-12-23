"""Mechanism and isolation checks for the matched R215 protocol."""

import unittest

import numpy as np
from test_stopped_value import STEP, chain, row

from benchmarks.flight215 import compare
from benchmarks.flight215_sources import Origins
from experiments import flight214, flight215
from experiments.flight215_run import enters_stopped
from namp.graph import DEAD, FAIL
from namp.regression import coarse_to_fine


class StoppedExperimentTests(unittest.TestCase):
    def test_matched_sources_and_unchanged_control(self):
        self.assertEqual(flight215.SOURCE, flight214.ROOT / "r214")
        self.assertFalse(set(flight214.TEST) & set(flight215.TEST))
        for group in flight214.GROUPS:
            tasks = flight215.study.tasks(group)
            self.assertFalse(set(flight215.TEST).intersection(c for c, t in tasks))
            self.assertEqual(len(set(tasks)), 14)
        a, b = [flight215.make(215201, "near", arm) for arm in flight215.ARMS]
        self.assertEqual(a.c, b.c)
        self.assertEqual(a.actions, b.actions)
        self.assertIsNone(a.stopped_value)
        self.assertEqual(b.stopped_value, -1.0)
        for p in (a, b):
            self.assertTrue(p.filter_self_loops and p.rerank_blend)
            self.assertTrue(p.center_on_state and p.limit_by_span and p.prioritize_inherited)
        np.testing.assert_array_equal(a.boundary.env.wind, b.boundary.env.wind)

    def test_stopped_source_travels_two_edges_but_not_from_failure_anchor(self):
        p, g = chain([[row(STEP)], [row(STEP)], [row(DEAD)]], signed=True)
        p.regions.signed = ledger = Origins()
        coarse_to_fine(p, [g])
        self.assertFalse(enters_stopped(g, g.rows[0][0]))
        self.assertEqual(ledger.trace(g, 0, row(FAIL)), (0, 0))
        np.testing.assert_allclose(ledger.trace(g, 0, g.rows[0][0]), (0.81, 0))
        np.testing.assert_allclose(
            ledger.visible(g.regions, (2,), g.regions.lookup((2,))), (0, 1)
        )
        self.assertAlmostEqual(g.read(0), -0.81)

    def test_common_history_ends_at_first_different_action(self):
        def log(action):
            return dict(
                env="paired",
                seed=1,
                task="near",
                log=[
                    dict(post=[0.0], action=[action], state=[action]),
                    dict(post=[action], action=[action], state=[action]),
                ],
            )

        result = compare(log(1), log(-1))
        self.assertEqual(
            (result["first_action"], result["first_score"], result["prefix"]), (1, 0, 1)
        )
