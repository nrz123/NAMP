"""Directed physical passage, one vote per fine cell, and span-free coarsening."""

from collections import Counter
from random import Random
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from experiments import flight226, flight227
from namp.coordinates import FineFrame
from namp.fixed_grid import GridRules, JointField, Window, draw_face
from namp.graph import DEAD, FAIL, GOAL, move
from namp.interface import LIVE
from namp.passage import PassageUpdates, classify


class PassageTests(TestCase):
    def test_two_of_three_one_success(self):
        field = JointField(FineFrame((1.0, 1.0), (0.0, 0.0)), unknown_variance=0.1)
        p = SimpleNamespace(
            regions=field,
            grid_rules=GridRules((9.0, 9.0), samples=2),
            d=2,
            fine_exp=(0, 0),
            boundary=SimpleNamespace(
                env=SimpleNamespace(s=(0.0, 0.0), feat=lambda s: s, steps=0)
            ),
            h=np.ones(2),
            c=SimpleNamespace(seed=14, max_exp=4),
            metrics=Counter(),
            layer_decay=0.9,
        )
        p.window = Window(p)
        src, dest, exp = (0, 0), (1, 0), (1, 2)
        face = next(f for f in p.window.faces(src, exp, field.view(exp)) if f[2] == dest)
        self.assertEqual(len(set(face[3])), 2)
        self.assertTrue(all(x == 1 for x, y in face[3]))
        draws = draw_face([(1, 1), (0, 2)], 2, Random(5))
        self.assertEqual(len(set(draws)), 2)
        u = PassageUpdates()
        # B is [1.5, 3.5) x [-0.5, 3.5). Two controls pass B from
        # the same sample, neither ends in B. The second sample stays in A.
        for cell, end in zip(draws, (4.0, 1.2), strict=True):
            u.probes[cell] = (np.array([[cell, (end, cell[1])]] * 2), np.zeros((2, 1)))
            path = u.probes[cell][0]
            u.extrema[cell] = path.min(axis=(0, 1)), path.max(axis=(0, 1))
        [row] = u.sample_faces(p, src, exp, [(0, 1, dest, draws)])
        self.assertEqual(row.action, ("face", 0, 1, 1, 2))
        self.assertEqual(row.prob, {(move(src, dest), 1): 0.5, (DEAD, 1): 0.5})
        self.assertEqual(p.metrics["passage_only_votes"], 1)
        self.assertEqual(set(u.probes), set(draws))
        # A face smaller than the requested sample has no repeated votes.
        [row] = u.sample_faces(p, src, exp, [(0, 1, dest, draws * 2)])
        self.assertEqual(row.action, ("face", 0, 1, 1, 2))
        reverse = (2, 1)
        u.probes[reverse] = (np.array([[reverse, (3.0, 1.0)]]), np.zeros((1, 1)))
        u.extrema[reverse] = reverse, (3.0, 1.0)
        self.assertFalse(u.sample_faces(p, dest, exp, [(0, -1, src, (reverse,))]))

    def vote(self, path, events=(0, 0), radii=(9.0, 9.0)):
        labels, only = classify(
            np.array([[path]], float),
            np.array([[events]]),
            np.array([[1.0, 0.0]]),
            np.array([[2.0, 1.0]]),
            np.zeros(2),
            np.array(radii),
        )
        return labels[0], bool(only[0])

    def test_joint_time_overlap_and_terminal(self):
        self.assertEqual(self.vote([(0, 0.5), (0.1, 0.5), (1, 0.5)]), (LIVE, False))
        self.assertEqual(self.vote([(0, 0.5), (3, 0.5), (4, 0.5)]), (LIVE, True))
        self.assertEqual(self.vote([(0, 0.5), (1.2, 0.9), (0, 1.5)]), (LIVE, True))
        self.assertEqual(self.vote([(0, 0.5), (0.5, 2), (3, 2)]), (None, False))
        self.assertEqual(self.vote([(0, 0), (2, 2), (4, 2)]), (None, False))
        self.assertEqual(self.vote([(0, 0.5), (3, 0.5), (4, 0.5)], (-1, 0)), (LIVE, True))
        for flag, label in ((1, GOAL), (-1, FAIL)):
            self.assertEqual(
                self.vote([(0, 0.5), (1.5, 0.5), (3, 0.5)], (flag, 0)), (label, False)
            )
            self.assertEqual(
                self.vote([(0, 0.5), (0.4, 0.5), (3, 0.5)], (flag, 0)), (None, False)
            )
        self.assertEqual(
            self.vote([(0, 0.5), (4, 0.5), (5, 0.5)], radii=(2.5, 1.0)), (LIVE, True)
        )
        self.assertEqual(
            self.vote([(0, 0.5), (0, 3), (1.5, 0.5)], radii=(3.0, 1.0)), (None, False)
        )

    def test_exact_path_reuse_and_events(self):
        p = flight227.make(226101, "near")
        env = p.boundary.env
        env.begin()
        x = env.s.copy()
        y = x.copy()
        y[:3] += [1.0, -0.3, 0.2]
        states = np.array([x, y])
        n = len(p.actions)
        before = env.calls
        paths = p.paths.fetch(states, p.actions, p.metrics)
        np.testing.assert_array_equal(paths, p.paths.fetch(states, p.actions, p.metrics))
        self.assertEqual(env.calls - before, n)
        self.assertEqual(p.metrics["face_calls"], n)
        self.assertEqual(p.metrics["translated_predictions"], 3 * n)
        self.assertEqual(paths.shape, (2, n, 6, 12))
        for s, path in zip(states, paths, strict=True):
            xs = np.tile(s, (n, 1))
            real, _ = env.predict_paths(xs, p.actions, p.translation_axes)
            np.testing.assert_array_equal(path, real)
            np.testing.assert_array_equal(path[:, -1], env.predict_many(xs, p.actions))
        paths[0, 0, 0, :3] = env.goal
        paths[1, 0, 0, 2] = 1.0
        labels = env.path_events(paths)
        expected = [env.event(z) for z in paths.reshape(-1, 12)]
        np.testing.assert_equal(labels.ravel(), expected)
        np.testing.assert_array_equal(env.s, x)

    def test_real_search_does_not_consult_span(self):
        p = flight227.make(226102, "near", budget=flight226.Budget(depth=4))
        self.assertFalse(p.limit_by_span)
        env = p.boundary.env
        env.begin()
        with patch("namp.search.span_limits", side_effect=AssertionError):
            p.plan()
        self.assertGreater(p.metrics["abstract_models_built"], 0)
        self.assertGreater(p.metrics["passage_only_votes"], 0)
        self.assertEqual(p.metrics["span_stops"], 0)
        self.assertEqual(
            env.calls, 57 + sum(p.metrics[f + "_calls"] for f in ("fine", "face", "continuous"))
        )
        self.assertTrue(np.all(p.scale_limits == p.window.limits))
