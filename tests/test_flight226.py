"""Focused planning keeps real measurements, caps and stopped mass intact."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from experiments import flight225, flight226
from namp.focused import Focus, FocusedFaces, FocusedUpdates, concentrate, shortlist
from namp.graph import DEAD, FAIL, GOAL
from namp.interface import LIVE, face_row
from namp.soft_policy import SoftPolicy


class FocusedTests(TestCase):
    def test_controls_preserve_idle_and_exploration(self):
        actions = [(i,) for i in range(-4, 5)]
        for k in (0, 1, 2):
            picked = shortlist(actions, [(3,), (2,), (-4,), (0,)], 4, k)
            self.assertEqual(len(picked), 4)
            self.assertTrue({(3,), (2,), (0,)} <= set(picked))
        self.assertNotEqual(
            shortlist(actions, [(3,), (2,)], 4, 0), shortlist(actions, [(3,), (2,)], 4, 1)
        )
        for kw in (dict(controls=2), dict(faces=0), dict(concentration=1)):
            with self.assertRaises(ValueError):
                Focus(**kw)
        for kw in (dict(depth=0), dict(cpu=float("nan")), dict(calls=-1), dict(calls=56)):
            with self.assertRaises(ValueError):
                flight226.Budget(**kw)

    def test_advantage_and_soft_support(self):
        w = concentrate(np.array([[0.5, 0.5, 0.4, -np.inf]]), SoftPolicy(top_k=2), 0, 0.84)
        np.testing.assert_allclose(w, [[0.92, 0.08, 0, 0]])

    def test_face_priority_and_fallback(self):
        p = SimpleNamespace(
            grid_rules=SimpleNamespace(preference=1),
            focus=Focus(faces=1),
            metrics=Counter(),
            layer_decay=0.9,
        )
        faces = [(0, 1, (1, 0), (1, 2, 3, 4)), (1, 1, (0, 1), (5, 6, 7, 8))]
        for capable in [True, False]:
            u = FocusedUpdates()
            order = []

            def outcomes(planner, cell, exp):
                order.append(cell)
                if cell <= 4:
                    return {(1, 0): LIVE}
                return {(0, 1): LIVE} if capable and cell == 5 else {}

            u.outcomes = outcomes
            rows = u.sample_faces(p, (0, 0), (2, 0), faces)
            self.assertEqual(order[:4], [5, 6, 7, 8])
            self.assertEqual(len(rows), 1)
            if capable:
                self.assertEqual(len(order), 4)
                self.assertEqual(rows[0].action, ("face", 1, 1, 1, 4))
                self.assertAlmostEqual(rows[0].prob[DEAD, 1], 0.75)
            else:
                self.assertEqual(order[4:], [1, 2, 3, 4])
                self.assertEqual(rows[0].action, ("face", 0, 1, 4, 4))
        self.assertEqual(p.metrics["face_fallbacks"], 1)
        self.assertEqual(p.metrics["faces_deferred"], 1)

    def test_prefer_new_cell_except_when_only_failure_or_goal(self):
        g = SimpleNamespace(
            policy=SoftPolicy(top_k=2),
            iteration=0,
            focus=Focus(),
            exp=(1,),
            rules=SimpleNamespace(preference=1),
            point_ix={(0,): 0, (1,): 1},
            n=2,
            destination=lambda i, label: (i + label[1][0],),
        )

        def weights(back, forward):
            g.rows = [
                [],
                [
                    face_row((1,), (0,), 0, -1, [back] * 4, 0.9),
                    face_row((1,), (2,), 0, 1, [forward] * 4, 0.9),
                ],
            ]
            return FocusedFaces.policy_weights(g, np.array([[0.0, 0.0], [0.5, 0.1]]))[1]

        np.testing.assert_equal(weights(LIVE, LIVE), [0.0, 1.0])
        self.assertGreater(weights(LIVE, FAIL)[0], 0.9)
        self.assertGreater(weights(GOAL, LIVE)[0], 0.9)

    def test_full_planner_depth_cost_and_root(self):
        p = flight226.make(224101, "forward")
        before = p.boundary.env.s.copy()
        p.boundary.env.begin()
        self.assertEqual(p.c.depth, 24)
        self.assertEqual(p.boundary.env.ceiling, 8000)
        self.assertEqual(p.boundary.env.cpu_budget, 3.0)
        observed = []

        def observe(levels, g, stage):
            if stage != "begin":
                return
            chain = next(z for (graph, _), z in p.chain_cache.items() if graph is g)
            self.assertLess(chain["mass_error"], 1e-9)
            if g.source_exp is None:
                self.assertEqual([r.action for r in g.rows[0][:17]], p.actions)
                for i, group in enumerate(g.groups[1:], 1):
                    self.assertEqual(p.boundary.point(group[0]), g.points[i])
                    self.assertIn(len(g.rows[i]), (6, 7, 17, 18))
                observed.append(
                    max(j for j, m in enumerate(chain["layers"]) if sum(m.values()) >= 0.05)
                )

        p.observe_backup = observe
        d = p.plan()
        self.assertGreater(max(observed), 12)
        self.assertEqual(len(p.regions.banks), 1)
        self.assertTrue(d.credits and all(c.matrix.shape[1] == 15 for c in d.credits))
        self.assertGreater(p.metrics["controls_omitted"], 0)
        self.assertEqual(p.metrics["interface_draws"], 4 * p.metrics["interfaces"])
        self.assertEqual(
            p.boundary.env.calls,
            57 + sum(p.metrics[k] for k in ("fine_calls", "face_calls", "continuous_calls")),
        )
        np.testing.assert_array_equal(before, p.boundary.env.s)
        p.execute(d)
        p.boundary.env.begin()
        self.assertEqual(p.remaining_calls(p.boundary.env), 8000)

    def test_weak_request_does_not_trigger_extra_passes(self):
        p = flight226.make(226101, "forward")
        p.boundary.env.begin()
        d = p.plan()
        self.assertGreaterEqual(len(d.passes), p.c.value_iterations)
        self.assertLessEqual(len(d.passes), p.c.value_iterations + p.c.root_extra_iterations)
        for step in d.passes:
            if "request" in step:
                self.assertNotEqual(step["request"][0], "fallback")

    def test_baseline_and_hard_cut(self):
        a = flight225.make(224101, "near")
        b = flight226.make(224101, "near", focus=None, budget=flight226.OLD)
        a.boundary.env.begin()
        x = a.plan()
        y, reason, calls, _ = flight226.plan(b)
        self.assertIsNone(reason)
        self.assertEqual((x.passes, x.candidates, x.action), (y.passes, y.candidates, y.action))
        self.assertEqual(calls, a.boundary.env.calls)
        c = flight226.make(224101, "forward", budget=flight226.Budget(calls=70))
        d, cut, calls, _ = flight226.plan(c)
        self.assertIsNone(d)
        self.assertEqual((cut, calls, c.boundary.env.steps), ("calls", 70, 0))


class PhysicalPaths(TestCase):
    def test_exact_continuity_deadline_and_absorption(self):
        from namp.graph import move
        from namp.witness import measured_returns

        def row(label, to, cost=0.0):
            return SimpleNamespace(
                prob={(label, 1): 1.0}, front={(label, 1): {to: 1.0}}, cost=cost, rewards={}
            )

        step = move((0,), (1,))
        goal = move((1,), (2,), GOAL)
        rows = {
            (0, "a"): row(step, 1, 0.1),
            (1, "b"): row(goal, 2, 0.02),
            (0, "c"): row(step, 3),
            (0, "d"): row(DEAD, 1),
        }
        rows[0, "d"].front.clear()
        targets = {(0, "a"): 1, (1, "b"): 2, (0, "c"): 3, (0, "d"): 1}

        def values(horizon, blocked=None):
            def event(handle):
                return -1 if handle == blocked else int(handle == 2)

            return measured_returns(0, rows, targets, event, 0.9, horizon)

        self.assertEqual(values(1), {})
        # Handles 1 and 3 have the same cell displacement but are distinct.
        self.assertEqual(set(values(2)), {"a"})
        self.assertAlmostEqual(values(2)["a"], 0.9 * (0.9 - 0.02) - 0.1)
        self.assertEqual(values(2, blocked=1), {})
        self.assertEqual(values(2, blocked=2), {})
        self.assertEqual(values(0), {})

    def test_early_stop_keeps_base_iterations_and_real_execution(self):
        p = flight226.make(224101, "near")
        p.boundary.env.begin()
        d = p.plan()
        self.assertEqual(len(d.passes), p.c.value_iterations)
        self.assertEqual(p.metrics["supported_previews"], 1)
        self.assertIn(d.action, p.root_predictions)
        self.assertEqual(p.boundary.env.steps, 0)
        p.execute(d)
        self.assertEqual(p.boundary.env.steps, 1)
