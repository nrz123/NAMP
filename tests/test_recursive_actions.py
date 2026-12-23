"""Analytic one-dimensional laws, clipped grids and full flight execution."""

import unittest
from dataclasses import replace
from itertools import product
from unittest.mock import patch

import numpy as np

from experiments import flight218, flight219
from experiments.flight_training import Frozen
from experiments.hover180_run import Exhausted
from namp import ActionBlend, Environment, RegionPlanner, RiskConfig, StateDomain, fine
from namp.abstraction import Projection, abstract_model
from namp.coordinates import FineFrame
from namp.diffusion import diffuse
from namp.domain import Grid
from namp.graph import DEAD, GOAL, LawRow, LawView
from namp.recursive import children, use_recursive_actions
from namp.regression import coarse_to_fine


class Line(Environment):
    actions = [[-1], [0], [1]]
    limit = 12
    gamma = 0.9

    def initial(self, rng):
        return [0]

    def transition(self, state, action):
        return state + action

    def event(self, state):
        return 0

    def score(self, state):
        return 0.0


def start(env=None, **kwargs):
    cfg = RiskConfig(
        budget=2, budget_cap=5, prune=0, support_penalty=0, effect=0, max_scales=4, **kwargs
    )
    p = RegionPlanner(env or Line(123), cfg, engine="direct", control=ActionBlend(top_k=1))
    use_recursive_actions(p, temperature=1.0)
    p.boundary.frame = FineFrame([1.0], [0.0])
    p.regions.start_queries()
    p.plan_root = p.boundary.root()
    p.increment = p.updates_factory()
    p.increment.begin()
    graph = fine.model(p, [p.plan_root])
    return p, graph


def lift(p, graph, exp):
    z = diffuse(p, graph)
    return abstract_model(p, graph.law_view(z["selected"]), (exp,))


class GeometryTests(unittest.TestCase):
    def test_inverse(self):
        self.assertEqual(list(children((1,), (0,), (1,))), [(1,), (2,)])
        self.assertEqual(list(children((0,), (0,), (1,))), [(-1,), (0,)])
        self.assertEqual(list(children((-1,), (0,), (1,))), [(-3,), (-2,)])
        self.assertEqual(len(list(children((1, -1, 0), (0, 0, 2), (1, 2, 2)))), 8)
        with self.assertRaises(ValueError):
            list(children((1,), (0,), (0,)))

    def test_forward_inverse_at_clipped_edges_and_periodic_seams(self):
        for moving in (True, False):
            grid = Grid(
                FineFrame([0.7, 0.9], [0.17, -0.93]),
                StateDomain(((-2, 3), (-3, 3)), periodic=(1,)),
                moving=moving,
            )
            for old, new in [((0, 0), (1, 1)), ((0, 0), (2, 1)), ((1, 1), (3, 3))]:

                def axes(exp):
                    return product(*(range(a, b + 1) for a, b in grid.ranges(exp).values()))

                ref = {k: set() for k in axes(new)}
                row = LawRow(0, {(DEAD, 1): 1}, {(DEAD, 1): 1}, frozenset())
                points = tuple(axes(old))
                source = LawView(old, points, (row,) * len(points), 0)
                projection = Projection(source, new, grid)
                for pt in points:
                    ref[projection.map_point(pt)].add(pt)
                for parent, expected in ref.items():
                    group = list(children(parent, old, new, grid))
                    self.assertEqual(set(group), expected)
                    self.assertEqual(len(group), len(expected))

    def test_chain_only_contains_root_but_both_sources_are_present(self):
        p, fine_graph = start()
        self.assertEqual(fine_graph.points, [(0,)])
        with patch("namp.abstraction._interpolate", side_effect=AssertionError):
            g = lift(p, fine_graph, 1)
        self.assertEqual(g.groups[0], ((-1,), (0,)))
        self.assertEqual(g.n, 5)
        for point, group, rows in zip(g.points, g.groups, g.rows):
            x = point[0] * 2
            self.assertEqual(group, ((x - 1,), (x,)))
            self.assertEqual([r.action for r in rows], [("abstract", k) for k in group])
            for row, sign in zip(rows, (-1, 1)):
                self.assertFalse(row.inferred)
                self.assertEqual(row.prob, {(DEAD, 1): 0.5, (("delta", (sign,)), 1): 0.5})
        self.assertEqual(p.metrics["off_chain_leaves"], 9)
        self.assertEqual(p.metrics["recursive_frontier"], 4)
        self.assertLess(diffuse(p, g)["mass_error"], 1e-12)
        self.assertEqual(p.boundary.env.steps, 0)

    def test_frontier_cap_does_not_cap_the_number_of_children(self):
        p, g = start(interp_budget=1)
        upper = lift(p, g, 2)
        self.assertEqual(upper.n, 2)
        for pt, group in zip(upper.points, upper.groups):
            self.assertEqual(len(p.increment.groups[(2,), pt][0]), 4)
            self.assertEqual(group, ((4 * pt[0] - 2,), (4 * pt[0] + 1,)))
        self.assertEqual(p.metrics["removed_self_loops"], 4)
        self.assertEqual(p.metrics["recursive_extra"], 1)
        self.assertLess(diffuse(p, upper)["mass_error"], 1e-12)

    def test_identical_laws_still_give_two_independent_actions(self):
        class Equal(Line):
            def transition(self, state, action):
                return state + 2

        p, g = start(Equal(123))
        upper = lift(p, g, 1)
        a, b = upper.rows[0]
        self.assertEqual(a.prob, b.prob)
        self.assertNotEqual(a.action, b.action)

    def test_three_lifts_recurse_through_immediate_children(self):
        p, g = start()
        levels = [g]
        for exp in (1, 2, 3):
            g = lift(p, g, exp)
            levels.append(g)
            self.assertEqual(g.groups[0], ((-1,), (0,)))
            for row, sign in zip(g.rows[0], (-1, 1)):
                prob = 2.0 ** (-exp)
                self.assertAlmostEqual(row.prob[("delta", (sign,)), 1], prob)
                self.assertAlmostEqual(row.prob[DEAD, 1], 1 - prob)
            self.assertLess(diffuse(p, g)["mass_error"], 1e-12)
        self.assertGreater(p.metrics["geometry_group_hits"], 0)
        self.assertIn(((0,), (-7,)), p.increment.laws)
        self.assertNotIn((-7,), levels[0].point_ix)
        coarse_to_fine(p, levels)
        self.assertEqual(p.metrics["complete_iterations"], 1)

    def test_missing_successors_use_signed_distances_before_recursive_softmax(self):
        class Ends(Line):
            def region_anchor(self, feature):
                x = feature[0]
                return 1 if x >= 2 else -1 if x <= -2 else None

            def anchor_distances(self, feature):
                x = feature[0]
                return ((max(0, 2 - x), 1), (max(0, 2 + x), -1))

        p, g = start(Ends(123))
        gain = np.exp(-1) - np.exp(-3)
        self.assertAlmostEqual(g.scores(0)[2], 0.9 * gain)
        self.assertAlmostEqual(g.scores(0)[0], -0.9 * gain)
        upper = lift(p, g, 1)
        expected = 1 / (1 + np.exp(-2 * 0.9 * gain))
        self.assertAlmostEqual(g.weights[0, 2], expected)
        self.assertAlmostEqual(upper.rows[0][1].prob[(("delta", (1,)), 1)], expected)
        self.assertEqual(p.regions.revision, 0)
        self.assertIsNone(g.regions.lookup((1,)))
        self.assertFalse(g.regions.covered((1,)))

    def test_values_change_softmax_but_not_the_physics(self):
        p, g = start()
        p.regions.view((0,)).update_region((1,), 0.8, 0.0)
        first = lift(p, g, 1)
        before = p.boundary.env.calls
        edge = (("delta", (1,)), 1)
        self.assertAlmostEqual(first.rows[0][1].prob[edge], 1 / (1 + np.exp(-0.72)))
        p.regions.view((0,)).update_region((1,), -0.8, 0.0)
        p.increment.begin()
        g = fine.model(p, [p.plan_root])
        second = lift(p, g, 1)
        self.assertAlmostEqual(second.rows[0][1].prob[edge], 1 / (1 + np.exp(0.72)))
        self.assertEqual(p.boundary.env.calls, before)

    def test_value_softmax_is_applied_again_at_next_scale(self):
        p, g = start()
        p.regions.view((1,)).update_region((1,), 0.8, 0.0)
        middle = lift(p, g, 1)
        other = lift(p, middle, 2)
        # The right child of the coarsest root is middle point 0. Its Q
        # distribution must be computed before further projection.
        scores = middle.scores(0)[:2]
        weight = np.exp(scores - max(scores))
        weight /= weight.sum()
        self.assertGreater(abs(weight[0] - weight[1]), 0.01)
        edge = (("delta", (1,)), 1)
        expected = weight[1] * middle.rows[0][1].prob[edge]
        self.assertAlmostEqual(other.rows[0][1].prob[edge], expected)
        np.testing.assert_allclose(middle.weights[0], weight)

    def test_full_self_loop_never_penalizes_survivor_or_enters_next_level(self):
        class Right(Line):
            def transition(self, state, action):
                return state + 1

        p, g = start(Right(1))
        p.c = replace(p.c, support_penalty=0.005, law_tau=0.25)
        for depth in (1, 2, 3):
            g = lift(p, g, depth)
            for point, group, rows in zip(g.points, g.groups, g.rows):
                self.assertEqual(len(p.increment.groups[(depth,), point][0]), 2)
                self.assertEqual(group, ((2 * point[0],),))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0].action, ("abstract", group[0]))
                self.assertEqual(rows[0].support, 1.0)
                self.assertEqual(rows[0].cost, 0.0)
                self.assertEqual(rows[0].prob, {(("delta", (1,)), 1): 1.0})
            np.testing.assert_equal(g.weights, np.ones((g.n, 1)))
        self.assertEqual(p.metrics["geometry_actions"], p.metrics["removed_self_loops"])

    def test_partial_loop_is_only_accounting_even_in_support(self):
        class Asymmetric(Line):
            def transition(self, state, action):
                return state + (2 if action[0] > 0 else action[0])

        p, g = start(Asymmetric(1))
        p.c = replace(p.c, support_penalty=0.005, law_tau=0.25)
        g = lift(p, g, 1)
        left, right = g.rows[0]
        # -1 and +2 moves cross both ways from -1. From 0 only +2 crosses.
        # The two live laws have L1 distance 0.5, not 1.0 including the stop.
        self.assertNotIn((DEAD, 1), left.prob)
        self.assertAlmostEqual(right.prob[DEAD, 1], 0.5)
        self.assertAlmostEqual(left.prob[("delta", (-1,)), 1], 0.5)
        self.assertAlmostEqual(right.prob[("delta", (1,)), 1], 0.5)
        self.assertEqual(right.coefficient[DEAD], 0.0)
        self.assertAlmostEqual(left.support, (1 + np.exp(-0.25 / 0.25)) / 2)
        self.assertAlmostEqual(right.support, left.support)
        self.assertLess(diffuse(p, g)["mass_error"], 1e-12)

    def test_dead_sources_leave_a_boundary_without_any_child_action(self):
        class Static(Line):
            def transition(self, state, action):
                return state

        p, g = start(Static(543))
        upper = lift(p, g, 1)
        self.assertEqual(len(p.increment.groups[(1,), (0,)][0]), 2)
        self.assertEqual(p.increment.groups[(1,), (0,)][1], [])
        self.assertEqual(upper.groups[0], ())
        self.assertEqual([r.action for r in upper.rows[0]], [("stopped", (0,))])
        self.assertEqual(p.metrics["geometry_actions"], 0)
        self.assertEqual(p.metrics["removed_self_loops"], 2)
        self.assertEqual(upper.read(0), -1)
        self.assertEqual(diffuse(p, upper)["events"][DEAD], 1)
        self.assertEqual(p.metrics["recursive_frontier"], 0)

    def test_anchor_absorbs_before_recursive_queries(self):
        class AlwaysGoal(Line):
            def region_anchor(self, feature):
                return 1 if feature[0] == 0 else None

        p, g = start(AlwaysGoal(123))
        calls = p.boundary.env.calls
        upper = lift(p, g, 1)
        self.assertEqual(diffuse(p, upper)["events"][GOAL], 1)
        self.assertEqual(p.boundary.env.calls, calls)

    def test_interruption_never_publishes_a_partial_group(self):
        p, graph = start()
        with patch.object(p.boundary.env, "predict", side_effect=Exhausted):
            with self.assertRaises(Exhausted):
                lift(p, graph, 1)
        self.assertNotIn(((1,), (0,)), p.increment.groups)
        self.assertNotIn((1,), p.increment.graphs)

    def test_full_planner(self):
        self.assertEqual(flight219.SOURCE, flight218.ROOT / "A")
        p = flight219.make(218203, "forward", cls=Frozen)
        self.assertFalse(p.direct_interpolation)
        d = p.plan()
        self.assertGreater(p.metrics["off_chain_leaves"], 0)
        self.assertGreater(p.metrics["recursive_frontier"], 0)
        self.assertGreater(len(d.credits), 0)
        self.assertTrue(all(max(z["nodes"]) <= 20 for z in d.passes))
        self.assertEqual(p.metrics["interpolated_points_built"], 0)
        p.execute(d)
        self.assertEqual(p.boundary.env.steps, 1)
