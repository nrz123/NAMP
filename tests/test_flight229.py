"""Regression cases for directed refinement and physical execution checks."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from experiments import flight226, flight228, flight229
from namp.continuation import review
from namp.fixed_grid import Window
from namp.focused import Focus, FocusedFaces
from namp.graph import DEAD, move
from namp.interface import LIVE, face_row
from namp.passage import PassageUpdates
from namp.refinement import AdaptivePassage, PhysicalView, SingleWeightFaces, augment
from namp.soft_policy import SoftPolicy


class RefinementTests(TestCase):
    def test_partial_goal_is_not_a_terminal_fine_cell(self):
        old = flight228.make(226107, "middle")
        p = flight229.make(226107, "middle")
        env = p.boundary.env
        g = p.regions.view(p.fine_exp)
        self.assertIsInstance(g, PhysicalView)
        before = old.regions.view(old.fine_exp)
        x = env.s.copy()
        x[:3] = env.goal
        k = p.boundary.point(p.boundary.register(x))
        self.assertEqual(before.anchor(k), 1.0)
        self.assertFalse(env.whole_goal(*g.bounds(k)))
        self.assertIsNone(g.anchor(k))
        self.assertEqual(p.regions.read(x), 1.0)
        self.assertEqual(env.event(x), 1)
        self.assertTrue(env.whole_goal(env.goal - 0.1, env.goal + 0.1))
        lo, hi = g.bounds(k)
        x[:3] = [
            a + 1e-5 if g - a > b - g else b - 1e-5
            for a, b, g in zip(lo[:3], hi[:3], env.goal, strict=True)
        ]
        self.assertEqual(p.boundary.point(p.boundary.register(x)), k)
        self.assertNotEqual(env.event(x), 1)
        self.assertIsNone(p.regions.read(x))

    def test_preference_and_transition_are_separate(self):
        a, b, c = (0,), (1,), (-1,)
        rows = [
            face_row(a, b, 0, 1, [LIVE, None], 0.97),
            face_row(a, c, 0, -1, [LIVE, LIVE], 0.97),
        ]
        g = SimpleNamespace(
            exp=(1,),
            rules=flight228.PAIRED,
            iteration=0,
            focus=Focus(concentration=0),
            policy=SoftPolicy(),
            rows=[rows],
            point_ix={a: 0},
            n=1,
            destination=lambda i, k: k[1],
            connectivity_prior=SingleWeightFaces.connectivity_prior,
        )
        weights = FocusedFaces.policy_weights(g, np.zeros((1, 2)))
        np.testing.assert_allclose(weights, [[0.5, 0.5]])
        self.assertEqual(rows[0].prob[(DEAD, 1)], 0.5)
        self.assertEqual(rows[0].coefficient[move(a, b)], 0.485)
        g.connectivity_prior = True
        np.testing.assert_allclose(
            FocusedFaces.policy_weights(g, np.zeros((1, 2))), [[1 / 3, 2 / 3]]
        )

    def test_augmented_draws_stay_on_the_source_side(self):
        p = flight229.make(226102, "near")
        w = Window(p)
        point = (0,) * 12
        exp = (0,) * 6 + (3,) + (0,) * 5
        for axis, sign, dest, draws in w.faces(point, exp, p.regions.view(exp)):
            extra = augment(w, point, exp, axis, sign, draws)
            self.assertFalse(set(draws) & set(extra))
            self.assertEqual(len(extra), 0 if axis == 6 else 2)
            for cell in extra:
                self.assertEqual(w.project(cell, exp), point)
                y = list(cell)
                y[axis] += sign
                self.assertEqual(w.project(y, exp), dest)

    def test_missing_actions_and_indivisible_budget(self):
        a, b = (0, 0), (1, 0)
        cells = ((0, 0), (0, 1))

        def fake(u, p, exp, faces):
            for axis, sign, dest, draws in faces:
                for c in draws:
                    u.probes[c] = True
                votes = [None, None] if isinstance(u, AdaptivePassage) else [LIVE, None]
                p.metrics["face_calls"] += 2 * len(u.face_controls(p))
                yield axis, sign, dest, votes

        for cap in (15, 16):
            p = SimpleNamespace(
                probe_actions=list(range(9)),
                extra_actions=list(range(9, 17)),
                focus=Focus(),
                layer_decay=0.97,
                grid_rules=flight228.PAIRED,
                refinement_cap=cap,
                metrics=Counter(),
            )
            u = AdaptivePassage()
            u.allowance = lambda planner: cap
            with patch.object(PassageUpdates, "ballots", fake):
                rows = u.sample_faces(p, a, (0, 1), [(0, 1, b, cells)])
            self.assertEqual(bool(rows), cap == 16)
            self.assertLessEqual(u.spent, cap)
            self.assertEqual(p.metrics["interface_draws"], 2)
            if rows:
                self.assertEqual(rows[0].action, ("face", 0, 1, 1, 2))
                self.assertEqual(p.metrics["face_calls"], 34)
                self.assertEqual(p.metrics["recovered_faces"], 1)
                self.assertEqual(p.metrics["rescued_votes"], 1)

    def test_split_votes_and_free_cross_face_recovery(self):
        # A is one cell wide on X. Its opposite faces can share the
        # initial draws and the extra controls on a shared cell.
        p = SimpleNamespace(
            probe_actions=list(range(9)),
            extra_actions=list(range(9, 17)),
            focus=Focus(),
            layer_decay=0.97,
            grid_rules=flight228.PAIRED,
            refinement_cap=42,
            metrics=Counter(),
            window=SimpleNamespace(seed=5, intervals=lambda pt, e: [(0, 0), (0, 3)]),
        )
        u = AdaptivePassage()
        u.allowance = lambda planner: 42
        pair = ((0, 0), (0, 1))
        faces = [(0, 1, (1, 0), pair), (0, -1, (-1, 0), pair[1:])]

        def fake(u, p, exp, faces):
            for axis, sign, dest, draws in faces:
                labels = []
                for c in draws:
                    if c not in u.probes:
                        p.metrics["face_calls"] += len(u.face_controls(p))
                        u.probes[c] = True
                    if isinstance(u, AdaptivePassage):
                        hit = sign > 0 and c[1] in (0, 2)
                    else:
                        hit = c[1] == 1
                    labels.append(LIVE if hit else None)
                yield axis, sign, dest, labels

        with patch.object(PassageUpdates, "ballots", fake):
            rows = u.sample_faces(p, (0, 0), (0, 2), faces)
        self.assertEqual(
            [r.action for r in rows], [("face", 0, -1, 1, 1), ("face", 0, 1, 3, 4)]
        )
        self.assertEqual(p.metrics["interface_hits"], 4)
        self.assertEqual(p.metrics["interface_draws"], 5)
        self.assertEqual(p.metrics["recovered_faces"], 1)
        self.assertEqual(u.spent, 2 * 9 + 2 * 8)
        self.assertEqual(rows[1].prob[(DEAD, 1)], 0.25)

    def test_physical_review_preserves_horizon_and_whole_batches(self):
        # Both root actions are admissible. Only the second reaches the
        # physical goal after a neutral step, despite a lower regional score.
        actions = [(0.0,), (1.0,)]
        rows = [SimpleNamespace(action=a, stopped=False) for a in actions]
        graph = SimpleNamespace(
            rows=[rows], root=0, regions=SimpleNamespace(anchor=lambda k: None)
        )
        env = SimpleNamespace(
            limit=2, steps=0, feat=lambda s: s, event=lambda s: int(s[0] == 3.0)
        )

        def predict(states, controls):
            self.assertEqual(controls, [(0.0,), (0.0,)])
            return np.array(states) + 1.0

        env.predict_many = predict
        sim = SimpleNamespace(
            env=env, event=lambda h: 0, state=lambda h: np.array([h]), point=lambda h: h
        )
        p = SimpleNamespace(
            boundary=sim,
            root_predictions=dict(zip(actions, [1, 2], strict=True)),
            metrics=Counter(),
            actions=actions,
            plan_root=0,
            increment=SimpleNamespace(targets={}),
            c=SimpleNamespace(depth=24),
            review_horizon=6,
            row_cache={},
            layer_decay=0.97,
            window=SimpleNamespace(contains=lambda x: True),
            remaining_calls=lambda env: 1,
        )
        scores = np.array([0.8, -0.4])
        self.assertEqual(review(p, graph, scores, 0)[0], 0)
        self.assertFalse(p.metrics["review_calls"])
        p.remaining_calls = lambda env: 2
        chosen, info = review(p, graph, scores, 0)
        self.assertEqual(chosen, 1)
        self.assertEqual(info["calls"], 2)
        self.assertEqual(info["witness"], 0.97**2)
        env.steps = 1
        self.assertEqual(review(p, graph, scores, 0)[1]["calls"], 0)

    def test_stopped_but_safe_beats_live_failure(self):
        actions = [(0.0,), (1.0,)]
        rows = [
            [
                SimpleNamespace(action=actions[0], stopped=True),
                SimpleNamespace(action=actions[1], stopped=False),
            ]
        ]
        graph = SimpleNamespace(rows=rows, root=0)
        sim = SimpleNamespace(env=SimpleNamespace(steps=1, limit=16), event=lambda h: -h)
        p = SimpleNamespace(
            boundary=sim,
            root_predictions={actions[0]: 0, actions[1]: 1},
            actions=actions,
            c=SimpleNamespace(depth=24),
            metrics=Counter(),
        )
        pick, report = review(p, graph, [-1.0, 0.0], 1)
        self.assertEqual(pick, 0)
        self.assertTrue(report["fallback"])
        self.assertEqual(report["calls"], 0)
        self.assertEqual(p.metrics["avoided_failure"], 1)

    def test_full_plan_is_read_only_until_execute(self):
        p = flight229.make(226107, "near", budget=flight226.Budget(depth=4), refinement_cap=48)
        env = p.boundary.env
        env.begin()
        x = env.s.copy()
        wind = env.wind.copy()
        d = p.plan()
        np.testing.assert_array_equal(env.s, x)
        np.testing.assert_array_equal(env.wind, wind)
        self.assertEqual(env.steps, 0)
        self.assertFalse(p.limit_by_span)
        self.assertLessEqual(p.metrics["refinement_calls"], 48)
        self.assertLessEqual(p.metrics["review_calls"], 3 * 18)
        self.assertEqual(
            env.calls,
            57 + sum(p.metrics[f + "_calls"] for f in ("fine", "face", "continuous", "review")),
        )
        self.assertEqual(env.calls - 57, p.metrics["oracle_samples"])
        self.assertEqual(d.verification["continuation"]["calls"], p.metrics["review_calls"])
        self.assertTrue(all(c["mass_error"] < 1e-9 for c in p.chain_cache.values()))
        self.assertTrue(all(c.matrix.shape[1] == 15 for c in d.credits))
        p.execute(d)
        self.assertEqual(env.steps, 1)
