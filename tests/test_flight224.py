"""Fixed joint cells, measured directed crossings and bounded forward propagation."""

from collections import Counter
from dataclasses import replace
from math import exp
from random import Random
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from experiments.flight224 import DEFAULT, make
from namp import AnchorRegion
from namp.coordinates import FineFrame
from namp.fixed_grid import GridRules, JointField, Window, draw_face
from namp.graph import DEAD, GOAL, move
from namp.group_values import Pair
from namp.interface import LIVE, FaceGraph, InterfaceUpdates, face_row
from namp.soft_policy import SoftPolicy


class GridTests(TestCase):
    def field(self):
        return JointField(FineFrame((1.0, 1.0), (0.0, 0.0)), unknown_variance=0.1)

    def test_width_schedule_and_limits(self):
        for bad in (dict(samples=0), dict(widths=(2, 0)), dict(preference=-1)):
            with self.assertRaises(ValueError):
                GridRules((3.0,), **bad)
        with self.assertRaises(ValueError):
            make(223201, "near", rules=GridRules((1.0,)))
        rules = GridRules((2.0, 3.99), (3, 2, 1))
        self.assertEqual([rules.limit(i) for i in range(1, 6)], [3, 2, 1, 1, 1])
        w = self.window(rules)
        np.testing.assert_equal(w.limits, [1, 1])
        self.assertTrue(w.contains((2.2, -0.25)))
        self.assertFalse(w.contains((2.21, -0.25)))
        self.assertFalse(w.contains((0.2, 3.8)))

    def window(self, rules):
        env = SimpleNamespace(seed=14, s=(0.2, -0.25), feat=lambda s: s, steps=0)
        return Window(
            SimpleNamespace(
                grid_rules=rules,
                d=2,
                fine_exp=(0, 0),
                boundary=SimpleNamespace(env=env),
                h=np.ones(2),
                regions=self.field(),
                c=SimpleNamespace(seed=12, max_exp=4),
            )
        )

    def test_face_partition_and_sampling(self):
        w = self.window(GridRules((16.0, 16.0), samples=4))
        level = (2, 2)
        view = self.field().view(level)
        src = (-1, 0)
        self.assertEqual(view.bounds(src), ((-4.5, -0.5), (-0.5, 3.5)))
        faces = list(w.faces(src, level, view))
        self.assertEqual(faces, list(w.faces(src, level, view)))
        self.assertEqual(len(faces), 4)
        for axis, sign, dest, cells in faces:
            self.assertEqual(len(set(cells)), 4)
            for cell in cells:
                self.assertEqual(w.project(cell, level), src)
                other = list(cell)
                other[axis] += sign
                self.assertEqual(w.project(other, level), dest)
        self.assertEqual(draw_face([(1, 1)], 5, Random(9)), ((1,),) * 5)
        self.assertEqual(len(draw_face([(0, 255)] * 12, 5, Random(9))), 5)

    def test_directed_votes_keep_stopped_mass(self):
        a, b = (0, 0), (1, 0)
        r = face_row(a, b, 0, 1, [LIVE, None, GOAL, None], 0.9)
        self.assertEqual(r.action, ("face", 0, 1, 2, 4))
        self.assertEqual(
            r.prob, {(move(a, b), 1): 0.25, (move(a, b, GOAL), 1): 0.25, (DEAD, 1): 0.5}
        )
        self.assertIsNone(face_row(b, a, 0, -1, [None] * 4, 0.9))
        # Two controls land in the same target. They still carry one vote.
        u = InterfaceUpdates()
        u.probe = lambda p, k: [((2, 0), LIVE), ((3, 0), LIVE)]
        p = SimpleNamespace(window=self.window(GridRules((8.0, 8.0))))
        self.assertEqual(u.outcomes(p, (1, 0), (1, 1)), {(1, 0): LIVE})

    def test_full_face_count_and_budget_are_indivisible(self):
        w = self.window(GridRules((16.0, 16.0), samples=4))
        p = SimpleNamespace(
            window=w,
            regions=self.field(),
            layer_decay=0.9,
            metrics=Counter(),
            c=SimpleNamespace(depth=3, value_iterations=1, root_extra_iterations=0),
            boundary=SimpleNamespace(env=None),
            grid_rules=w.rules,
            actions=[0, 1],
            remaining_calls=lambda env: 1,
        )
        u = InterfaceUpdates()
        u.begin()
        point, level = (0, 0), (1, 2)
        self.assertFalse(u.affordable(p, point, level))
        self.assertFalse(u.probes or u.rows_cache)
        self.assertFalse(p.metrics["interface_draws"])
        p.remaining_calls = lambda env: 1000
        self.assertTrue(u.affordable(p, point, level))

        def probe(planner, cell):
            x, y = cell
            return [((x + 1, y), LIVE)] * 2 if y < 2 else []

        u.probe = probe
        rows = u.rows_at(p, point, level)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].action, ("face", 0, 1, 2, 4))
        self.assertEqual(rows[0].prob[(move(point, (1, 0)), 1)], 0.5)
        self.assertEqual(p.metrics["interface_draws"], 16)
        u.begin()
        self.assertIs(u.rows_at(p, point, level), rows)
        self.assertEqual(p.metrics["interface_draws"], 16)
        self.assertTrue(u.rows_at(p, (1, 0), level)[0].action[2] == 1)

    def test_preference_does_not_modify_face_law(self):
        rules = GridRules((20.0, 20.0))
        weights = rules.direction_weights(np.array([2, 0]), np.eye(2, dtype=int))
        self.assertLess(weights[0], weights[1])
        rows = [
            face_row((0, 0), pt, i, 1, [LIVE] * 4, 0.9) for i, pt in enumerate([(1, 0), (0, 1)])
        ]
        graph = FaceGraph([()], [rows], (2, 0), [(0, 0)], (0, 0))
        graph.rules = rules
        graph.policy = SoftPolicy()
        graph.iteration = 0
        graph.regions = graph.store = self.field().view((2, 0))
        for _ in range(2):
            self.assertEqual(int(graph.plan_select()[0]), 1)
            np.testing.assert_allclose(graph.weights, [[0.2, 0.8]])
        self.assertEqual(rows[0].prob[(move((0, 0), (1, 0)), 1)], 1.0)

    def test_joint_values_are_lazy_signed_and_anchors_are_fixed(self):
        f = JointField(
            FineFrame((1.0,), (0.0,)),
            (AnchorRegion((1.5,), (2.5,), 1.0), AnchorRegion((-3.5,), (-2.5,), -1.0)),
            unknown_variance=0.0,
        )
        v = f.view((0,))
        item = v.vector((0,))
        self.assertAlmostEqual(item.negative, -exp(-2.5))
        self.assertAlmostEqual(item.positive, exp(-1.5))
        self.assertEqual((f.box_count, f.revision), (0, 0))
        self.assertIsNone(v.lookup((0,)))
        v.write_layer([((i,), 1.0, Pair(-0.1, 0.5)) for i in (0, -3, 2)], 0.5)
        self.assertEqual((f.box_count, f.revision), (1, 1))
        self.assertEqual(v.vector((2,)).value, 1)
        self.assertEqual(v.vector((-3,)).value, -1)
        self.assertAlmostEqual(v.vector((0,)).value, 0.4)
        v.write_layer([((0,), 1.0, Pair(-0.2, 0.2))], 0.5)
        self.assertAlmostEqual(v.vector((0,)).value, 0.2)
        f.finish_action()
        self.assertAlmostEqual(f.read((0.23,)), 0.2)
        with self.assertRaises(ValueError):
            f.recenter(FineFrame((1.0,), (0.1,)))


class Integration(TestCase):
    def test_physical_root_persistent_grid_and_search_origin(self):
        p = make(223201, "near")
        b = p.boundary
        e = b.env
        field = p.regions
        frame = b.frame
        self.assertEqual(len(field.banks), 1)
        self.assertEqual(field.banks[0].axes, tuple(range(12)))
        self.assertIsNone(b.b)
        self.assertFalse(b.exact_nodes)
        self.assertFalse(p.translation_axes)
        for step in range(2):
            e.begin()
            d = p.plan()
            self.assertEqual(p.window.origin, tuple(e.feat(e.s)))
            self.assertIs(b.frame, frame)
            self.assertIs(p.regions, field)
            self.assertEqual(b.state(d.root).tolist(), e.s.tolist())
            target = p.root_predictions[d.action]
            np.testing.assert_allclose(
                b.state(target), e.predict(e.s, np.asarray(d.action)), rtol=0, atol=1e-10
            )
            self.assertEqual(p.row_cache[d.root, d.action].action, d.action)
            before = field.revision
            p.execute(d)
            self.assertEqual(before, field.revision)
            self.assertNotEqual(tuple(e.feat(e.s)), p.window.origin)
        self.assertGreater(field.revision, 0)
        self.assertNotEqual(p.window.origin, frame.origin)

    def test_full_coarse_graph_limits_and_feedback(self):
        p = make(223201, "middle", rules=replace(DEFAULT, widths=(2, 1)))
        seen = []

        def inspect(levels, g, stage):
            if stage != "begin":
                return
            chain = next(z for (graph, _), z in p.chain_cache.items() if graph is g)
            self.assertLess(chain["mass_error"], 1e-9)
            self.assertEqual(
                g.points[g.root], p.window.project(p.boundary.point(p.plan_root), g.exp)
            )
            for depth, mass in enumerate(chain["layers"][1:], 1):
                self.assertLessEqual(len(mass), p.grid_rules.limit(depth))
            if g.source_exp is None:
                for k, handles in zip(g.points, g.groups, strict=True):
                    self.assertEqual(p.boundary.point(handles[0]), k)
            else:
                for choices in g.rows:
                    for row in choices:
                        if row.action[0] == "face":
                            _, axis, sign, n, m = row.action
                            self.assertEqual(m, DEFAULT.samples)
                            self.assertAlmostEqual(1 - row.prob.get((DEAD, 1), 0.0), n / m)
                            seen.append((axis, sign, n))

        p.observe_backup = inspect
        p.boundary.env.begin()
        d = p.plan()
        self.assertTrue(seen)
        self.assertGreater(p.metrics["interface_sources"], 0)
        self.assertTrue(d.credits)
        self.assertTrue(all(c.matrix.shape[1] == 15 for c in d.credits))
        self.assertEqual(p.metrics["complete_iterations"], len(d.passes))
        self.assertGreater(p.metrics["outside_window"], 0)
        self.assertEqual(p.metrics["oracle_samples"] + 57, p.boundary.env.calls)
