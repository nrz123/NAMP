"""Exercise the actual matrix path against an independent scalar graph."""

import unittest
from collections import Counter, defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.hover184 import run
from namp import AnchorRegion, Config, RegionField, RegionPlanner, fine, policy
from namp.abstraction import Projection
from namp.coordinates import FineFrame
from namp.diffusion import ForwardChain, diffuse
from namp.graph import (
    DEAD,
    FAIL,
    GOAL,
    PRUNED,
    LawRow,
    LawView,
    Model,
    Row,
    discounted_coefficients,
)
from namp.matrix import MatrixModel, MatrixProjection, projected_control
from namp.regional import RegionalMemory
from scenarios.tanks import Dual


def planner(anchors=()):
    mem = RegionalMemory(anchors)
    mem.indexed = True
    field = mem.bind(SimpleNamespace(frame=FineFrame((1,), (0,)), env=None))
    return SimpleNamespace(
        c=Config(),
        memory=mem,
        regions=field,
        branch_anchors=set(),
        visits=defaultdict(Counter),
        chain_cache={},
        metrics=Counter(),
    )


def graph(p, kind, rows):
    g = kind([[] for _ in rows], rows, (0,), [(i,) for i in range(len(rows))])
    p.memory.attach(p, g)
    policy.bind_bonus(p, g)
    return g


def row(probs, front=None):
    data = {(k, 1): v for k, v in probs.items()}
    return Row((0,), data, discounted_coefficients(data, 0.9), 0.0, front or {}, {1}, data)


def dx(n):
    return ("delta", (n,))


class TestMatrix(unittest.TestCase):
    def test_exact_axis_index_latest_and_fallback(self):
        frame = FineFrame((0.5, 0.25), (1.0, -1.0))
        x, y = RegionField(frame), RegionField(frame)
        x.start_queries()
        rng = np.random.default_rng(128)
        for t in range(90):
            exp = (6, 1) if t == 84 else tuple(rng.integers(0, 4, 2))
            point = tuple(rng.integers(-4, 5, 2))
            for f in (x, y):
                f.view(exp).update_region(point, t, 0.65, 0.3)
            for k in rng.integers(-12, 13, (12, 2)):
                self.assertEqual(x.view((0, 0)).lookup(k), y.view((0, 0)).lookup(k))
            self.assertEqual(x._index is None, t >= 84)

    def test_matrix_never_uses_scalar_edge_advance(self):
        p = planner([AnchorRegion((3.5,), (4.5,), 0.75)])
        rows = [
            [row({dx(2): 0.5, dx(1): 0.25, dx(8): 0.25})],
            [row({dx(2): 0.5, dx(-1): 0.25, dx(7): 0.25})],
            [row({dx(1): 0.5, dx(2): 0.25, FAIL: 0.25})],
            [row({PRUNED: 0.125, GOAL: 0.5, DEAD: 0.375})],
        ]
        expected = diffuse(p, graph(p, Model, rows))
        g = graph(p, MatrixModel, rows)
        with patch.object(ForwardChain, "_edges", side_effect=AssertionError):
            z = diffuse(p, g)
        for k in ("paths", "arrivals", "anchors", "events", "layers", "front"):
            self.assertEqual(z[k], expected[k])
        self.assertAlmostEqual(z["mass_error"], 0)
        self.assertEqual(z["arrivals"][3], 0.375)

    def test_fine_admission_and_partial_witnesses(self):
        # The second layer visits 2 before 1, but ties in the patch budget use 1 first.
        def simulate(kind):
            p = planner()
            rows = [
                [row({dx(2): 0.5, dx(1): 0.5})],
                [row({dx(4): 1}, {(dx(4), 1): {8: 0.25, 11: 0.25}})],
                [row({dx(6): 0.5, dx(3): 0.5}, {(dx(6), 1): {9: 0.5}, (dx(3), 1): {8: 0.5}})],
            ]
            g = graph(p, kind, rows)
            chain = ForwardChain(0)
            sel = g.plan_select()
            chain.advance(g, sel)
            candidates = []

            def admit(_, edges):
                masses, witnesses = (
                    edges.admissions()
                    if hasattr(edges, "admissions")
                    else fine._candidates(edges)
                )
                candidates.append((masses.most_common(), witnesses))
                return {(8,): 3}

            chain.advance(g, sel, admit)
            return candidates, chain.mass, chain.front, chain.events, chain.mass_error

        self.assertEqual(simulate(MatrixModel), simulate(Model))

    def test_selection_reused_only_until_a_write_or_override(self):
        p = planner()
        g = graph(p, MatrixModel, [[row({dx(-1): 1.0}), row({dx(1): 1.0})]])
        first = g.plan_select()
        self.assertIs(g.plan_select(), first)
        p.regions.view((0,)).update_region((1,), 0.9, 0.75)
        self.assertEqual(g.plan_select()[0], 1)
        g.root_choice = 0
        self.assertEqual(g.plan_select()[0], 0)
        self.assertAlmostEqual(g.scores()[0, 1], 0.81)

    def test_projection_duration_terminals_and_unbounded_coordinates(self):
        for start in [-3, 2**70 + 1, -(2**71)]:
            law = {
                (dx(-1), 1): 0.25,
                (dx(2), 2): 0.25,
                (("delta", (2,), FAIL), 1): 0.25,
                (GOAL, 1): 0.25,
            }
            v = LawView((0,), ((start,),), (LawRow(0, law, law, frozenset({1})),), 0)
            a, b = Projection(v, (2,)), MatrixProjection(v, (2,), {})
            self.assertEqual(a.mapped, b.mapped)
            self.assertEqual(a.law(0, law), b.law(0, law))
            self.assertEqual(a.route(0, a.law(0, law)), b.route(0, b.law(0, law)))

    def test_fast_fit_is_bounded_and_moves_towards_optimum(self):
        choices = [SimpleNamespace(action=(a,)) for a in (-1.0, 0.0, 1.0)]
        a = projected_control(choices, np.array([-1.69, -0.09, -0.49]))
        self.assertAlmostEqual(a[0], 0.3, places=2)
        self.assertEqual(projected_control(choices, np.array([0.0, 1.0, 2.0])), (1.0,))

    def test_frozen_real_flight_and_full_interpolation(self):
        for arm in ("off_root", "on_all"):
            left = run(185102, arm, "audit", engine="reference")
            right = run(185102, arm, "audit", engine="matrix")
            self.assertIsNone(left["stop"])
            self.assertEqual(left["details"]["decision"], right["details"]["decision"])
            self.assertEqual(left["calls"], right["calls"])
            self.assertEqual(left["candidates"], right["candidates"])
            self.assertEqual(left["paths"], right["paths"])

    def test_default_and_input_errors(self):
        with self.assertRaises(ValueError):
            RegionPlanner(Dual(435100), engine="oops")
        p = RegionPlanner(Dual(435100), root_only=True)
        self.assertEqual(p.engine, "matrix")
        with patch.object(ForwardChain, "_edges", side_effect=AssertionError):
            d = p.plan()
            p.execute(d)
        self.assertEqual(p.boundary.env.steps, 1)
        self.assertIsNone(p.boundary._event_cache)
