"""Cross-check block propagation against joint physics and the signed C interface."""

import json
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch
from scipy.sparse import csr_matrix, hstack

from experiments import flight_factors, flight_markov
from namp import fine
from namp.attention import AttentionPriorC, adaptive_input
from namp.conditional import GroupFrontier
from namp.diffusion import ForwardChain
from namp.factor_transport import ActiveGroups, FactorFine, FactorFrontier
from namp.group_values import Pair
from namp.markov import Blocks
from namp.training import _encode, _identity, _restore, _snapshot
from namp.value_input import ValuePriorC, signed_input


def block(x, v, r):
    return Blocks((x, 0, 0), (v, 0, 0), (r, 0, 0, 0, 0, 0))


class ConditionalTests(TestCase):
    def test_independent_rows_share_sources_without_cross_products(self):
        initial = {0: block(1, 2, 0), 1: block(1, 4, 1), 2: block(2, 4, 0)}
        active = ActiveGroups.build(initial, {0: 0.2, 1: 0.5, 2: 0.3})
        np.testing.assert_allclose(active.x.mass, [0.7, 0.3])
        np.testing.assert_allclose(active.v.mass, [0.2, 0.8])
        np.testing.assert_allclose(active.r.mass, [0.5, 0.5])
        a, b, c = block(1, 7, 1), block(2, 8, 0), block(1, 8, 1)
        groups, flow = active.advance([0, 0, 1, 2], [0.75, 0.25, 0.8, 1], [a, b, a, c])
        np.testing.assert_allclose(flow, [0.15, 0.05, 0.4, 0.3])
        x, v, r = groups
        self.assertAlmostEqual(x.rows[0, 0], 0.55 / 0.7)
        np.testing.assert_allclose(x.mass, [0.85, 0.05])
        np.testing.assert_allclose(v.mass, [0.55, 0.35])
        np.testing.assert_allclose(r.mass, [0.85, 0.05])
        # Stop b, coalesce both a arrivals, and expand again at the surviving mass.
        next_layer = ActiveGroups(*(g.retain([3, None, 3, 4]) for g in groups))
        self.assertEqual(len(next_layer.x.vertices), 1)
        self.assertEqual(len(next_layer.v.vertices), 2)
        _, next_flow = next_layer.advance([3, 4], [1, 1], [a, c])
        np.testing.assert_allclose(next_flow, [0.55, 0.3])
        self.assertAlmostEqual(sum(next_flow), 0.85)

    def test_all_terminal_layer_has_no_surviving_links(self):
        active = ActiveGroups.build({0: block(0, 0, 0)}, {0: 1.0})
        groups, flow = active.advance([], [], [])
        self.assertEqual(len(flow), 0)
        self.assertTrue(all(not group.vertices for group in groups))

    def test_random_sparse_propagation_with_collisions_and_stops(self):
        rng = np.random.default_rng(218)
        support = {i: block(i % 5, i % 3, i % 4) for i in range(19)}
        masses = dict(enumerate(rng.dirichlet(np.ones(19))))
        groups = ActiveGroups.build(support, masses)
        for _ in range(8):
            sources, weights, targets, direct = [], [], [], []
            for node, mass in masses.items():
                for w in rng.dirichlet(np.ones(5))[:4]:
                    sources.append(node)
                    weights.append(w)
                    targets.append(block(*rng.integers(0, 3, 3)))
                    direct.append(w * mass)
            factors, flow = groups.advance(sources, weights, targets)
            np.testing.assert_allclose(flow, direct, atol=1e-15, rtol=1e-13)
            ids = {}
            routes = [
                ids.setdefault(t, len(ids)) if i % 9 else None for i, t in enumerate(targets)
            ]
            masses = {}
            for j, weight in zip(routes, direct, strict=True):
                if j is not None:
                    masses[j] = masses.get(j, 0.0) + weight
            groups = ActiveGroups(*(g.retain(routes) for g in factors))
            self.assertAlmostEqual(sum(groups.v.mass), sum(masses.values()))

    def test_fine_layer_matches_joint_operator_and_does_not_register_candidates(self):
        p = flight_factors.make(222201, "near")
        p.boundary.env.begin()
        p._center_chart()
        p.plan_root = p.boundary.root()
        p.increment = p.updates_factory()
        _, graph, z = fine.build(p, p.plan_root)
        self.assertIsInstance(graph, FactorFine)
        self.assertLess(z["mass_error"], 1e-12)
        self.assertEqual(len(p.boundary._states), 1)
        self.assertTrue(all(isinstance(k, Blocks) for k in p.root_predictions.values()))
        selected = graph.plan_select()
        chain = ForwardChain(graph.root)
        for _ in range(3):
            if not chain.mass:
                break
            grouped = FactorFrontier(graph, chain)
            joint = GroupFrontier(graph, chain, selected)
            original = dict(zip(joint.targets, joint.mass, strict=True))
            self.assertEqual(set(grouped.targets), set(original))
            for key, amount in zip(grouped.targets, grouped.mass, strict=True):
                self.assertAlmostEqual(amount, original[key])
            grouped.propagate(chain, {})
            self.assertAlmostEqual(sum(chain.mass.values()) + sum(chain.events.values()), 1)
            self.assertAlmostEqual(sum(chain.active_groups.r.mass), sum(chain.mass.values()))
        self.assertGreater(p.metrics["conditional_routes"], p.metrics["r_vertices"])

    def test_full_decision_credits_coarse_layers_and_real_execution(self):
        p = flight_factors.make(222201, "near")
        env = p.boundary.env
        env.begin()
        d = p.plan()
        self.assertGreater(p.metrics["coarse_factor_layers"], 0)
        self.assertGreater(p.metrics["fine_factor_layers"], 0)
        self.assertTrue(d.credits)
        for c in d.credits:
            values = c.matrix.toarray()
            n = len(c.features.entries)
            self.assertEqual(values.shape[1], 15)
            self.assertTrue((values[:n, -2] <= 0).all())
            self.assertTrue((values[:n, -1] >= 0).all())
            self.assertTrue(np.any(values[:n, -2:]))
            self.assertFalse(np.any(values[n:, -2:]))
        self.assertEqual(env.steps, 0)
        self.assertEqual(env.calls, p.metrics["oracle_samples"] + 57)
        self.assertTrue(all(b.records for b in p.regions.banks))
        p.execute(d)
        self.assertEqual(env.steps, 1)
        env.begin()
        second = p.plan()
        self.assertTrue(second.candidates)
        self.assertTrue(all(t["nodes"] for t in second.passes))


class ValueInputTests(TestCase):
    def test_sorted_rows_first_arrivals_and_requery_after_backup(self):
        points = [(3,), (2,), (2.1,), (2.2,), (30,)]
        data = {k: Pair(-i / 10, 1 - i / 10) for i, k in enumerate(points)}
        view = SimpleNamespace(center=lambda k: (int(k[0]),), vector=data.__getitem__)
        fine_graph = SimpleNamespace(
            points=points, regions=view, stopped_boundary=lambda i: None
        )
        original = dict(layers=[{0: 1}, {1: 0.2, 2: 0.6, 4: 0.2}, {3: 0.2}])
        chart = SimpleNamespace(points=[(3,), (2,), (30,)], exp=np.zeros(1, dtype=int))
        z = dict(
            root=0, arrivals={0: 1, 1: 0.8, 2: 0.2}, physical_sources=(fine_graph, original)
        )
        cfg = SimpleNamespace(c_window=5, max_exp=3)
        features, base, _ = adaptive_input(chart, z, cfg, [1])
        before = signed_input(chart, z, features, base)
        np.testing.assert_allclose(
            before.toarray()[:, -2:], [[-0.175, 0.825], [0, 1], [-0.4, 0.6], [0, 0], [0, 0]]
        )
        data[(3,)] = Pair(-0.9, 0.1)
        after = signed_input(chart, z, features, base)
        np.testing.assert_allclose(after.toarray()[1, -2:], [-0.9, 0.1])
        np.testing.assert_allclose(before.toarray()[1, -2:], [0, 1])

    def test_legacy_parameters_active_signed_columns_and_training(self):
        base = AttentionPriorC(2, 5, 101)
        c = ValuePriorC(2, 5, 101)
        c.restore_weights(base.checkpoint_weights())
        self.assertEqual(np.linalg.matrix_rank(c.checkpoint_weights()["embed"]), 5)
        matrix = csr_matrix([[0, 0, 1], [1, -1, 0.25]])
        zero = hstack((matrix, csr_matrix((2, 2))), format="csr")
        torch.testing.assert_close(base(matrix), c(zero))
        for pair in [(-0.5, 0), (0, 0.5), (-0.5, 0.5)]:
            valued = hstack((matrix, csr_matrix([pair, [0, 0]])), format="csr")
            self.assertGreater(float((c.prior(valued) - c.prior(zero)).abs().max()), 1e-8)
        start = c.checkpoint_weights()["embed"][-2:]
        c.update(valued, [1, 0], 1.0, "test", heads=torch.tensor([0, 1]))
        self.assertTrue(
            np.all(np.linalg.norm(c.checkpoint_weights()["embed"][-2:] - start, axis=1) > 0)
        )

    def test_restore_previous_puct_and_round_trip_new_weights(self):
        old = flight_markov.make(222201, "near")
        old.boundary.env.begin()
        d = old.plan()
        c = d.credits[0]
        c.node.update(c.target, 0.5)
        p = flight_factors.make(222201, "near")
        identity = _identity(p)
        self.assertEqual(identity, _identity(old))
        _restore(p, json.loads(_encode(_snapshot(old, identity, 3))), identity)
        self.assertEqual(len(p.tree), len(old.tree))
        self.assertGreater(sum(float(n.visits.sum()) for n in p.tree.values()), 0)
        np.testing.assert_array_equal(
            p.C.checkpoint_weights()["embed"][:13], old.C.checkpoint_weights()["embed"]
        )
        q = flight_factors.make(222201, "near")
        _restore(q, json.loads(_encode(_snapshot(p, identity, 3))), identity)
        np.testing.assert_array_equal(
            p.C.checkpoint_weights()["embed"], q.C.checkpoint_weights()["embed"]
        )
