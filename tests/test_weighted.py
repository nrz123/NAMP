"""Weighted control, including final post-backup choice and nominal safety."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.hover180 import CFG, Hover
from namp import ActionBlend, RegionPlanner
from namp.coordinates import FineFrame
from namp.weighted import final_control, representative_scores


class WeightedTests(unittest.TestCase):
    def test_top_gap_and_stable_negative_weights(self):
        actions = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]
        rule = ActionBlend(top_k=2, gap=0.05, temperature=0.02)
        for offset in (0, -500, 500):
            a, n = rule.combine(actions, np.array([0.0, -0.02, -0.03, -2.0]) + offset)
            self.assertEqual(n, 2)
            np.testing.assert_allclose(
                a, [1 / (1 + np.exp(-1)), 1 / (1 + np.exp(1))], atol=5.1e-8, rtol=0
            )
        self.assertEqual(rule.combine(actions, [0.0, -0.06, -1.0, -0.08]), (actions[0], 1))
        self.assertEqual(rule.combine(actions, [-np.inf] * 4), (None, 0))
        self.assertEqual(rule.combine(actions, [1.0, 1.0, 1.0, 1.0]), ((0.5, 0.5), 2))

    def test_parameters_and_singleton(self):
        for kwargs in (
            dict(top_k=0),
            dict(gap=-1),
            dict(temperature=0),
            dict(temperature=np.nan),
        ):
            with self.assertRaises(ValueError):
                ActionBlend(**kwargs)
        proposal = ActionBlend()
        self.assertEqual(proposal.combine([(1,), (-1,)], [0, -np.inf]), ((1,), 1))
        with self.assertRaises(ValueError):
            proposal.combine([(1,)], [np.nan])
        with self.assertRaises(ValueError):
            proposal.combine([(1,)], [0, 1])

    def test_unsafe_average_falls_back_to_highest_safe_control(self):
        a, b = (1.0,), (-1.0,)
        sim = SimpleNamespace(event=lambda h: -int(h == 2), point=lambda h: (h,))
        p = SimpleNamespace(
            actions=[a, b],
            boundary=sim,
            action_blend=ActionBlend(),
            root_predictions={a: 0, b: 1},
            plan_root=0,
        )
        p.increment = SimpleNamespace(
            row=lambda p, h, action: p.root_predictions.update({action: 2})
        )
        g = SimpleNamespace(regions=SimpleNamespace(anchor=lambda point: None))
        _, _, _, choice, report = final_control(p, g, np.array([0.01, 0.02]), None)
        self.assertTrue(report["rejected"])
        self.assertEqual(choice, 1)
        self.assertEqual(report["contributors"], 2)

    def test_every_level_and_final_control_use_physics_without_fitting(self):
        e = Hover(191201)
        p = RegionPlanner(e, CFG)
        self.assertIsInstance(p.action_blend, ActionBlend)
        self.assertFalse(p.c.fit)
        p.boundary.frame = FineFrame(
            [x["width"] for x in p.boundary.precision], p.boundary.frame.origin
        )
        compared = []

        def check(levels, g, phase):
            if phase != "begin" or g is not levels[-1]:
                return
            fine = levels[0]
            vals = fine.scores()
            for i, rs in enumerate(fine.rows):
                q = representative_scores(p, fine.groups[i][0], rs[: len(e.actions)])
                keep = np.isfinite(q)
                np.testing.assert_allclose(
                    q[keep], vals[i, : len(e.actions)][keep], atol=1e-14, rtol=0
                )
                self.assertLessEqual(len(rs), len(e.actions) + 1)
                compared.append(i)

        p.observe_backup = check
        with (
            patch("namp.fine._fit_control", side_effect=AssertionError),
            patch("namp.fine.minimize", side_effect=AssertionError),
            patch("namp.matrix.projected_control", side_effect=AssertionError),
        ):
            for _ in range(2):
                d = p.plan()
                self.assertFalse(p.fit_cache)
                self.assertIn(d.action, dict(d.candidates))
                blend = d.verification["blend"]
                if blend["rejected"]:
                    self.assertIn(d.action, p.actions)
                    self.assertNotEqual(d.action, blend["action"])
                    t = p.root_predictions[blend["action"]]
                    self.assertTrue(
                        p.row_cache[p.plan_root, blend["action"]].stopped
                        or p.boundary.event(t) < 0
                    )
                elif blend.get("displaced"):
                    self.assertIn(d.action, p.actions)
                    self.assertGreaterEqual(
                        dict(d.candidates)[d.action], blend["proposal_score"]
                    )
                else:
                    self.assertEqual(blend["action"], d.action)
                self.assertIn(d.action, p.root_predictions)
                predicted = p.boundary._states[p.root_predictions[d.action]]
                np.testing.assert_allclose(
                    predicted, e.transition(e.s, d.action), atol=1e-12, rtol=0
                )
                p.execute(d)
        self.assertTrue(compared)
        self.assertGreater(p.metrics["blend_candidates"], 0)
        self.assertEqual(p.metrics["direct_rows"], p.metrics["oracle_samples"])
        self.assertFalse(p.sample_banks)

    def test_legacy_replay_and_explicit_disable(self):
        p = RegionPlanner(Hover(191202), CFG, control="legacy_fit")
        self.assertIsNone(p.action_blend)
        self.assertTrue(p.c.fit)
        disabled = replace(CFG, fit=False)
        self.assertIsNone(RegionPlanner(Hover(191203), disabled).action_blend)
        with self.assertRaises(ValueError):
            RegionPlanner(Hover(191204), CFG, engine="matrix", control=ActionBlend())
        with self.assertRaises(ValueError):
            RegionPlanner(Hover(191204), CFG, control="unknown")


if __name__ == "__main__":
    unittest.main()
