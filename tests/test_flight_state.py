"""Actual physical nodes, projected coarse geometry and vector regional backups."""

import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np

from experiments import flight_anchor, flight_state
from namp import fine
from namp.coordinates import FineFrame
from namp.feedback import fork
from namp.graph import DEAD, FAIL, GOAL, effective_law
from namp.group_values import GroupField, Pair


def field():
    return GroupField(
        FineFrame([1] * 3, [0] * 3),
        groups=((0,), (1,), (2,)),
        unknown_variance=0.0036,
        moving=True,
    )


class GroupValueTest(unittest.TestCase):
    def test_same_group_written_once_and_signed_zero_is_assigned(self):
        a, b = (0, 0, 0), (0, 1, 2)
        samples = [(a, 0.75, Pair(-0.8, 0.8)), (b, 0.25, Pair(0, 0.4))]
        for order in [samples, samples[::-1]]:
            f = field()
            view = f.view((0,) * 3)
            self.assertNotIn(a, view)
            view.write_layer(order, 0.5)
            self.assertEqual([len(b.records) for b in f.banks], [1, 2, 2])
            self.assertEqual(f.revision, 5)
            x, v, r = view.boxes(a)
            shared, local = f.banks[0].lookup(x)
            self.assertTrue(local)
            self.assertAlmostEqual(shared.negative, -0.6)
            self.assertAlmostEqual(shared.positive, 0.7)
            self.assertEqual(f.banks[1].lookup(v)[0], Pair(-0.8, 0.8))
            self.assertEqual(f.banks[2].lookup(r)[0], Pair(-0.8, 0.8))
            self.assertAlmostEqual(view.vector(a).value, 0.1 / 3)
            # Partial group evidence contributes but does not mark all groups known.
            self.assertNotIn((0, 4, 5), view)
            self.assertAlmostEqual(view.vector((0, 4, 5)).positive, 0.7 / 3)
            view.write_layer([((4, 4, 4), 1, Pair(-0.5, 0.5))], 0.5)
            self.assertTrue(view.covered((4, 4, 4)))
            self.assertEqual(view.get((4, 4, 4)), 0)
            self.assertEqual(view.vector((4, 4, 4)), Pair(-0.5, 0.5))

    def test_recenter_and_coarse_inheritance_apply_once_per_group(self):
        f = field()
        a = (0, 0, 0)
        upper = f.view((1, 0, 0))
        lower = f.view(a)
        upper.write_layer([(a, 1, Pair(-0.6, 0.3))], 0.5)
        self.assertEqual(lower.provenance(a), "inherited")
        self.assertAlmostEqual(lower.vector(a).negative, -0.5)
        self.assertAlmostEqual(lower.vector(a).positive, 0.25)
        lower.write_layer([(a, 1, Pair(-0.1, 0.2))], 0.5)
        self.assertAlmostEqual(lower.vector(a).negative, -0.3)
        self.assertAlmostEqual(lower.vector(a).positive, 0.225)
        self.assertEqual(lower.provenance(a), "local")
        f.finish_action()
        f.recenter(FineFrame([1] * 3, [5] * 3))
        self.assertAlmostEqual(f.read(a), -0.075)
        self.assertIsNone(f.read((5, 5, 5)))

    def test_same_action_carries_opposed_terminal_mass(self):
        view = field().view((0,) * 3)
        row = SimpleNamespace(
            coefficient={GOAL: 0.45, FAIL: 0.35, DEAD: 0}, cost=0.02, rewards={}
        )
        np.testing.assert_allclose(view.action(None, None, row), [-0.37, 0.45])


def initialized(task="reverse"):
    p = flight_state.make(222201, task)
    p.boundary.env.begin()
    p._center_chart()
    p.plan_root = p.boundary.root()
    p.increment = p.updates_factory()
    return p


class PhysicalPlanTest(unittest.TestCase):
    def test_two_states_in_one_cell_both_expand_from_their_own_physics(self):
        p = initialized()
        sim = p.boundary
        _, g, chain = fine.build(p, p.plan_root)
        cells = [sim.point(ids[0]) for ids in g.groups]
        self.assertLess(len(set(cells)), g.n)
        self.assertEqual(len(set(g.points)), g.n)
        self.assertLess(chain["mass_error"], 1e-12)
        for i, (handle,) in enumerate(g.groups):
            self.assertEqual(g.points[i], tuple(sim._states[handle]))
            self.assertEqual(g.regions.center(g.points[i]), cells[i])
            for row in g.rows[i]:
                dest = p.increment.targets[handle, row.action]
                if sim.event(dest) or row.stopped:
                    continue
                lab = next(iter(row.coefficient))
                self.assertEqual(g.destination(i, lab), sim.node(dest))
            target = p.increment.targets[handle, p.actions[0]]
            expected = sim.env.predict(sim._states[handle], np.asarray(p.actions[0]))
            np.testing.assert_allclose(sim._states[target], expected, rtol=0, atol=1e-12)
        chart, projected = g.search_chart(chain)
        self.assertEqual(len(chart.points), len(set(cells)))
        self.assertEqual(projected["arrivals"][projected["root"]], 1)
        coarse = g.coarse_view(p, chain)
        self.assertEqual(set(coarse.points), set(cells))
        for k, row in zip(coarse.points, coarse.rows, strict=True):
            self.assertAlmostEqual(sum(row.prob.values()), 1)
            self.assertEqual(len(p.increment.sources[k]), Counter(cells)[k])

    def test_subcell_motion_and_true_self_loop(self):
        p = initialized()
        sim = p.boundary
        p.increment.begin()
        s = sim.env.s.copy()
        a = sim.root()
        s[0] += 0.01 * p.h[0]
        b = sim.register(s)
        self.assertEqual(sim.point(a), sim.point(b))
        self.assertNotEqual(sim.node(a), sim.node(b))
        key = a, p.actions[0]
        edge = ("delta", (0,) * p.d), 1
        row = p.increment.assemble(p, key, b, edge, 0)
        self.assertFalse(row.stopped)
        self.assertEqual(row.front[("state", sim.node(b)), 1], {b: 1})
        self.assertTrue(p.increment.assemble(p, key, a, edge, 0).stopped)
        zero = {(("state", (0.0,) * p.d), 1): 1.0}
        self.assertEqual(effective_law(zero, 0.025), zero)

    def test_exact_prior_and_goal_do_not_absorb_an_entire_cell(self):
        p = initialized("near")
        env = p.boundary.env
        v = p.regions.view(p.fine_exp)
        direction = env.goal / np.linalg.norm(env.goal)
        on_edge = env.goal - env.radius * direction
        x, y = env.s.copy(), env.s.copy()
        x[:3] = on_edge - 1e-7 * direction
        y[:3] = on_edge + 1e-7 * direction
        x, y = tuple(x), tuple(y)
        self.assertEqual(v.center(x), v.center(y))
        self.assertIsNone(v.anchor(x))
        self.assertEqual(v.vector(y), Pair(0, 1))
        self.assertAlmostEqual(v.vector(x).positive, np.exp(-1e-7))
        self.assertNotIn(x, v)
        v.write_layer([(y, 1, Pair(-1, 0))], 0)
        self.assertEqual(p.regions.revision, 0)
        self.assertNotIn(x, v)

    def test_full_plan_and_execution(self):
        p = flight_state.make(222201, "near")
        self.assertFalse(flight_anchor.make(222201, "near").boundary.exact_nodes)
        env = p.boundary.env
        env.begin()
        d = p.plan()
        self.assertGreaterEqual(len(d.passes), 3)
        for step in d.passes:
            for key in ("before", "after"):
                self.assertAlmostEqual(sum(step[key + "_vector"]), step[key])
        self.assertTrue(d.credits)
        self.assertGreater(p.metrics["geometry_leaves"], 0)
        self.assertGreater(p.metrics["triple_links"], 0)
        self.assertTrue(all(bank.records for bank in p.regions.banks))
        v = p.regions.view(p.fine_exp)
        pairs = d.verification["q_vectors"]
        self.assertEqual(len(d.candidates), len(pairs))
        for i, ((a, score), (neg, pos)) in enumerate(zip(d.candidates, pairs, strict=True)):
            self.assertLessEqual(neg, 0)
            self.assertGreaterEqual(pos, 0)
            h = p.root_predictions[a]
            missing = not p.boundary.event(h) and p.boundary.node(h) not in v
            std = d.verification["risk"]["std"][i]
            expected = neg + pos - p.layer_decay * missing - p.c.risk_weight * std
            self.assertAlmostEqual(score, expected)
        shadow = fork(p)
        self.assertIsNot(shadow.regions.banks[0].records, p.regions.banks[0].records)
        p.execute(d)
        self.assertEqual(env.steps, 1)
        self.assertEqual(shadow.boundary.env.steps, 0)
        p._center_chart()
        self.assertTrue(p.regions.box_count)
        self.assertEqual(p.regions.frame.origin, tuple(env.s))

    def test_state_arms_share_full_physical_support_before_admission(self):
        plans = []
        for arm in ("split", "exact", "limited"):
            p = flight_state.make(222201, "reverse", arm)
            p.boundary.env.begin()
            p._center_chart()
            p.increment = p.updates_factory()
            p.plan_root = p.boundary.root()
            _, g, z = fine.build(p, p.plan_root)
            self.assertLess(z["mass_error"], 1e-12)
            self.assertEqual(len(g.points), len(set(g.points)))
            if arm != "limited":
                plans.append((g.points, z["layers"], z["events"]))
        self.assertEqual(*plans)
