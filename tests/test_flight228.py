"""Coordinated samples, directional votes and metered joint physics."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

from experiments import flight226, flight228
from namp.fixed_grid import Window
from namp.passage import PassageUpdates
from namp.shared_faces import PairedFaces, SampledPassage


class SamplingTests(TestCase):
    def design(self, ranges, seed=3):
        w = SimpleNamespace(seed=(seed, 0, 0), rules=flight228.PAIRED, draw_pairs={})
        return PairedFaces(w, ranges)

    def test_exact_face_and_singletons(self):
        draw = self.design([(-4, -1), (7, 7), (-1, 0)])
        for axis, edge in ((0, -1), (0, -4), (1, 7), (2, 0)):
            pair = draw(axis, edge)
            self.assertEqual(len(set(pair)), 2)
            for x, y, z in pair:
                self.assertEqual((x, y, z)[axis], edge)
                self.assertTrue(-4 <= x <= -1 and y == 7 and -1 <= z <= 0)
        self.assertEqual(draw(1, 7), self.design([(-4, -1), (7, 7), (-1, 0)])(1, 7))
        self.assertEqual(self.design([(-4, -1), (7, 7)])(0, -1), ((-1, 7),))

    def test_tangential_sampling(self):
        seen = [Counter(), Counter()]
        for seed in range(1200):
            draw = self.design([(0, 2), (4, 5), (0, 0)], seed)
            a, b = draw(2, 0)
            self.assertNotEqual(a[0], b[0])
            self.assertNotEqual(a[1], b[1])
            for i, cell in enumerate((a, b)):
                seen[i][cell] += 1
        for counts in seen:
            self.assertEqual(len(counts), 6)
            self.assertTrue(all(140 < n < 260 for n in counts.values()))

    def test_reuse_across_faces_and_translations(self):
        p = flight228.make(226102, "near", rules=flight228.PAIRED)
        p.window = Window(p)
        w = p.window
        e = (0,) * 6 + (1,) + (0,) * 5
        a = (0,) * 12
        b = (1,) + (0,) * 11
        view = p.regions.view(e)

        def faces(point):
            return {(i, sign): cells for i, sign, d, cells in w.faces(point, e, view)}

        fa, fb = faces(a), faces(b)
        self.assertEqual(fa[0, 1], fa[1, -1])
        self.assertEqual([x[1:] for x in fa[1, 1]], [x[1:] for x in fb[1, 1]])
        for (axis, sign), draws in fa.items():
            for cell in draws:
                self.assertEqual(w.project(cell, e), a)
                other = list(cell)
                other[axis] += sign
                dest = list(a)
                dest[axis] += sign
                self.assertEqual(w.project(other, e), tuple(dest))
        env = p.boundary.env
        env.begin()
        u = SampledPassage()
        before = env.calls
        u.prepare_paths(p, fa[0, 1])
        self.assertEqual(env.calls - before, 2 * len(p.probe_actions))
        u.prepare_paths(p, fa[1, -1])
        u.prepare_paths(p, fb[1, 1])
        self.assertEqual(env.calls - before, 2 * len(p.probe_actions))
        self.assertEqual(p.metrics["translated_predictions"], 2 * len(p.probe_actions))

    def test_admission_reserves_only_the_requested_controls(self):
        p = SimpleNamespace(
            actions=tuple(range(17)),
            probe_actions=tuple(range(9)),
            remaining_calls=lambda env: 18,
            grid_rules=flight228.PAIRED,
            window=SimpleNamespace(intervals=lambda k, e: [(0, 1)]),
            regions=SimpleNamespace(view=lambda e: SimpleNamespace(anchor=lambda k: None)),
            metrics=Counter(),
        )
        for cls, allowed in ((SampledPassage, True), (PassageUpdates, False)):
            u = cls()
            u.draws[(0,), (1,)] = [(0, 1, (1,), ((0,), (1,)))]
            u.allowance = lambda planner: 18
            self.assertEqual(u.affordable(p, (0,), (1,)), allowed)

    def test_probe_controls_do_not_change_real_actions(self):
        p = flight228.make(226102, "near")
        self.assertEqual(len(p.probe_actions), 9)
        self.assertEqual(len(p.actions), 17)
        self.assertTrue(all(sum(u != 0 for u in a) <= 1 for a in p.probe_actions))
        full = flight228.make(226102, "near", full_controls=True)
        self.assertEqual(tuple(p.actions), full.probe_actions)
        wide = flight228.make(226102, "near", rules=flight228.DEFAULT)
        self.assertIsNone(Window(wide).face_design)
        self.assertEqual(wide.grid_rules.samples, 4)

    def test_plan_and_execute(self):
        p = flight228.make(226104, "forward", budget=flight226.Budget(depth=4))
        env = p.boundary.env
        self.assertFalse(p.limit_by_span)
        self.assertEqual(len(p.actions), 17)
        frame = p.boundary.frame
        for i in range(2):
            env.begin()
            stats = p.metrics.copy()
            decision = p.plan()
            delta = p.metrics - stats
            self.assertIs(p.boundary.frame, frame)
            self.assertEqual(p.window.origin, tuple(env.s))
            self.assertGreater(delta["interface_hits"], 0)
            self.assertEqual(delta["face_calls"] % len(p.probe_actions), 0)
            self.assertLessEqual(
                delta["interface_draws"], p.grid_rules.samples * delta["interfaces"]
            )
            calls = env.calls - env.steps - env.start_calls
            self.assertEqual(
                calls,
                57 * (not i) + sum(delta[k + "_calls"] for k in ("fine", "face", "continuous")),
            )
            self.assertLessEqual(calls, env.call_budget)
            self.assertTrue(all(c.matrix.shape[1] == 15 for c in decision.credits))
            self.assertTrue(all(c["mass_error"] < 1e-9 for c in p.chain_cache.values()))
            p.execute(decision)
