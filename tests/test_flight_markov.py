"""Factor parents, linked probability support, physics and full planning."""

from collections import Counter
from unittest import TestCase

import numpy as np

from experiments import flight_markov, flight_state
from experiments.hover180_run import Exhausted
from namp import fine
from namp.conditional import GroupFrontier
from namp.diffusion import ForwardChain
from namp.markov import Blocks, MarkovGraph
from scenarios.flight_markov import GroupedMotion


class MarkovTests(TestCase):
    def setUp(self):
        self.p = flight_markov.make(222201, "near")
        self.sim = self.p.boundary
        self.env = self.sim.env
        self.env.begin()
        self.motion = GroupedMotion(self.sim)
        self.stats = Counter()

    def predict(self, state, actions):
        ids = self.motion.predict(self.sim.register(state), actions, self.stats)
        y = np.array([self.sim._states[j] for j in ids])
        expected = self.env.predict_many(np.tile(state, (len(actions), 1)), actions)
        np.testing.assert_allclose(y, expected, rtol=0, atol=1e-12)
        for j, direct in zip(ids, expected, strict=True):
            self.assertEqual(self.motion.endpoints[j].point(), self.sim.node(j))
            self.assertEqual(self.sim.point(j), self.sim.point(self.sim.register(direct)))
            self.assertEqual(self.sim.event(j), self.env.event(direct))
        return y

    def test_exact_cache_parents_across_order_subsets_and_thrust(self):
        x = self.env.s.copy()
        actions = self.p.actions
        y = self.predict(x, actions)
        self.assertEqual(self.stats["rotation_rows"], 15)
        self.assertEqual(self.stats["driver_rows"], 2)
        self.assertEqual(self.stats["velocity_rows"], 17)
        np.testing.assert_array_equal(y[:3, 3:6], np.tile(y[0, 3:6], (3, 1)))
        self.assertFalse(np.array_equal(y[0, 6:9], y[1, 6:9]))
        x[0] += 0.015
        self.predict(x, [actions[2], actions[1], actions[2]])
        self.assertEqual(self.stats["velocity_path_hits"], 3)
        x[6] += 0.11
        self.predict(x, actions[::-1])
        self.assertEqual(self.stats["velocity_rows"], 34)
        self.assertEqual(self.stats["driver_rows"], 17)
        self.predict(x, [(0.51, 0.0, 0.0, 0.0)])
        self.assertEqual(self.stats["driver_rows"], 18)
        self.assertEqual(self.stats["rotation_rows"], 15)
        for axis in (3, 9):
            x[axis] = np.nextafter(x[axis], np.inf)
            self.predict(x, actions[:1])
        self.assertEqual(self.stats["oracle_samples"], 17)

    def test_random_controls_and_multistep_against_direct_physics(self):
        rng = np.random.default_rng(724)
        s = self.env.s.copy()
        ref = s.copy()
        for _ in range(8):
            controls = rng.uniform(-1, 1, (32, 4))
            s = self.predict(s, controls)[0]
            ref = self.env.predict_many(ref[None], controls[:1])[0]
            np.testing.assert_allclose(s, ref, rtol=0, atol=1e-12)
        self.assertEqual(self.env.steps, 0)
        self.assertEqual(self.stats["position_rows"], 256)

    def test_shared_orientation_with_new_random_thrust_and_velocity(self):
        rng = np.random.default_rng(225)
        for _ in range(12):
            state = rng.uniform(-0.5, 0.5, 12)
            actions = rng.uniform(-1, 1, (16, 4))
            first = self.predict(state, actions)
            actions[:, 0] = rng.uniform(-1, 1, len(actions))
            state[:3] += 0.4
            state[6:9] -= 0.55
            second = self.predict(state, actions)
            np.testing.assert_array_equal(first[:, 3:6], second[:, 3:6])
            np.testing.assert_array_equal(first[:, 9:], second[:, 9:])
        self.assertEqual(self.stats["rotation_rows"], 192)
        self.assertEqual(self.stats["rotation_hits"], 192)
        self.assertEqual(self.stats["driver_rows"], 192)

    def test_exact_hover_and_position_dependent_terminal_share_rotation_only(self):
        a = self.p.actions[:1]
        zero = np.zeros(12)
        same = self.predict(zero, a)[0]
        np.testing.assert_array_equal(same, zero)
        self.assertEqual(self.stats["group_rechecks"], 1)
        goal = zero.copy()
        goal[:3] = self.env.goal
        self.assertEqual(self.env.event(self.predict(goal, a)[0]), 1)
        self.assertEqual(self.env.event(same), 0)
        self.assertEqual(self.stats["rotation_rows"], 1)

    def test_boundary_recheck_and_oracle_limit(self):
        x = self.env.s.copy()
        actions = self.p.actions[:1]
        x[2] += 1 - self.predict(x, actions)[0, 2]
        y = self.predict(x, actions)
        np.testing.assert_array_equal(y, self.env.predict_many(x[None], actions))
        self.assertEqual(self.stats["group_rechecks"], 1)
        self.assertEqual(self.stats["oracle_samples"], 2)
        self.env.ceiling = self.env.calls
        with self.assertRaises(Exhausted):
            self.motion.predict(self.sim.register(x), actions, self.stats)

    def test_softmax_moves_only_complete_joint_branches(self):
        p = self.p
        p._center_chart()
        p.plan_root = self.sim.root()
        p.increment = p.updates_factory()
        _, g, chain = fine.build(p, p.plan_root)
        self.assertIsInstance(g, MarkovGraph)
        self.assertLess(chain["mass_error"], 1e-12)
        selected = g.plan_select()
        i = g.root
        expected = Counter()
        for w, row in zip(g.weights[i][: len(g.rows[i])], g.rows[i], strict=True):
            if not w:
                continue
            (label,) = row.coefficient
            self.assertEqual(label[0], "groups")
            h = p.increment.targets[p.plan_root, row.action]
            self.assertEqual(label[1].point(), self.sim.node(h))
            expected[g.resolve(i, label)] += w
        self.assertGreater(len(expected), 1)
        f = GroupFrontier(g, ForwardChain(i), selected)
        self.assertEqual(set(f.targets), set(expected))
        for j, target in enumerate(f.targets):
            self.assertAlmostEqual(np.prod(f.factors.factors(j)), expected[target])
        self.assertAlmostEqual(sum(f.mass), 1)
        self.assertEqual(Blocks.split(self.sim.node(p.plan_root)).point(), tuple(self.env.s))

    def test_full_plan_preserves_both_channels_and_coarse_projection(self):
        ref = flight_state.make(222201, "near")
        ref.boundary.env.begin()
        a = ref.plan()
        b = self.p.plan()
        self.assertEqual(a.action, b.action)
        self.assertEqual([r[0] for r in a.candidates], [r[0] for r in b.candidates])
        np.testing.assert_allclose(
            a.verification["q_vectors"], b.verification["q_vectors"], rtol=0, atol=1e-12
        )
        self.assertEqual([t["nodes"] for t in a.passes], [t["nodes"] for t in b.passes])
        self.assertLess(self.env.calls, ref.boundary.env.calls)
        self.assertEqual(self.p.metrics["oracle_samples"], self.env.calls - 57)
        self.assertGreater(self.p.metrics["geometry_actions"], 0)
        self.assertGreater(self.p.metrics["off_chain_leaves"], 0)
        self.assertGreater(self.p.metrics["velocity_path_hits"], 0)
        self.assertTrue(all(bank.records for bank in self.p.regions.banks))
        self.p.execute(b)
        self.assertEqual(self.env.steps, 1)
