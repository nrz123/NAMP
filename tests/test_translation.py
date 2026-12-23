"""Safety labels, control identity, boundaries, and translation of physical steps."""

import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

from experiments import flight219, flight220
from experiments.flight_training import Frozen
from experiments.hover180_run import Exhausted
from namp import ActionBlend, Environment, RegionPlanner, RiskConfig
from namp.coordinates import FineFrame
from namp.dynamics import TranslationCache
from namp.graph import FAIL, GOAL, event_of
from namp.recursive import use_recursive_actions


class Track(Environment):
    translation_axes = (0,)
    actions = [[0], [-1], [1]]
    limit = 6

    def initial(self, rng):
        return [0, 0]

    def transition(self, state, action):
        return state + [action[0] + state[1], 0]

    def event(self, state):
        if state[0] < -1.5:
            return -1
        return int(state[0] >= 4)

    def score(self, state):
        return self.event(state)

    def waypoint_reward(self, state):
        return 0.25 if 1.5 <= state[0] < 2.5 else 0.0


def track():
    p = RegionPlanner(
        Track(220), RiskConfig(effect=0), engine="direct", control=ActionBlend(top_k=1)
    )
    use_recursive_actions(p, translation_axes=(0,))
    p.boundary.frame = FineFrame([1, 1], [0, 0])
    p.plan_root = p.boundary.root()
    p.increment = p.updates_factory()
    p.increment.begin()
    p.regions.start_queries()
    return p


class TranslationTests(unittest.TestCase):
    def test_declaration_validation_default_and_disable(self):
        p = track()
        for axes in [(True,), (0, 0), (1,), (-1,), (0.0,), (2,)]:
            with self.assertRaises(ValueError):
                use_recursive_actions(p, translation_axes=axes)
        use_recursive_actions(p, translation_axes=())
        self.assertEqual(p.translation_axes, ())
        with patch.object(p.boundary, "b", object()):
            with self.assertRaises(ValueError):
                use_recursive_actions(p, translation_axes=(0,))
        with patch.object(p.boundary.env, "translation_axes", ()):
            with self.assertRaises(ValueError):
                use_recursive_actions(p, translation_axes=(0,))

    def test_events_and_rewards_are_local(self):
        p = track()
        sim = p.boundary
        start = sim.env.calls
        action = (1.0,)

        def row(x):
            return p.increment.row(p, sim.register([x, 0]), action)

        ordinary, waypoint, goal, failure = [row(x) for x in [0, 1, 3, -3]]
        self.assertFalse(ordinary.rewards)
        self.assertAlmostEqual(sum(waypoint.rewards.values()), p.layer_decay * 0.25)
        self.assertEqual(event_of(next(iter(goal.prob))[0]), GOAL)
        self.assertEqual(event_of(next(iter(failure.prob))[0]), FAIL)
        self.assertTrue(goal.anchors)
        self.assertFalse(failure.anchors)
        self.assertEqual(sim.env.calls - start, 1)
        self.assertEqual(p.metrics["translated_predictions"], 3)
        self.assertEqual(sim.env.steps, 0)

    def test_key_ignores_only_selected_physical_axes(self):
        p = track()
        sim = p.boundary
        calls = sim.env.calls
        stats = Counter()
        bank = TranslationCache(sim, (0,))
        bank.predict(sim.root(), [(1.0,)], stats)
        # Miss and hit are interleaved. Targets must remain in requested order.
        out = bank.predict(sim.register([2, 0]), [(-1.0,), (1.0,), (0.0,)], stats)
        self.assertEqual([sim.point(h)[0] for h in out], [1, 3, 2])
        # Same lattice coordinate, physically distinct non-translated component.
        h = sim.register([2, 1e-12])
        self.assertEqual(sim.point(h), (2, 0))
        bank.predict(h, [(1.0,)], stats)
        self.assertEqual(stats["translated_predictions"], 1)
        self.assertEqual(sim.env.calls - calls, 4)

    def test_local_values_reweight_identical_transitions(self):
        p = track()
        view = p.regions.view(p.fine_exp)
        view.update_region((1, 0), 0.9, 0.0)
        view.update_region((2, 0), -0.9, 0.0)
        a = p.increment.law(p, p.fine_exp, (0, 0))
        b = p.increment.law(p, p.fine_exp, (1, 0))
        right = (("delta", (1, 0)), 1)
        self.assertGreater(a.prob[right], b.prob[right])
        self.assertGreater(p.metrics["translated_predictions"], 0)
        calls = p.boundary.env.calls
        p.increment.begin()
        p.increment.law(p, p.fine_exp, (0, 0))
        self.assertEqual(p.boundary.env.calls, calls)
        p.increment = p.updates_factory()
        p.increment.begin()
        p.increment.law(p, p.fine_exp, (0, 0))
        self.assertGreater(p.boundary.env.calls, calls)

    def test_mujoco_xy_and_xyz_match_source_physics(self):
        p = flight220.make(218208, "forward", cls=Frozen)
        sim = p.boundary
        env = sim.env
        env.begin()
        for axes in [(0,), (1, 2), (0, 1), (0, 1, 2)]:
            bank = TranslationCache(sim, axes)
            stats = Counter()
            bank.predict(sim.root(), p.actions, stats)
            x = env.s.copy()
            x[list(axes)] += np.array([0.995, -0.99, 0.99])[list(axes)]
            h = sim.register(x)
            actual = bank.predict(h, p.actions, stats)
            expected = sim.transition_batch([h], p.actions)
            self.assertEqual(actual, expected)
            self.assertEqual(stats["translated_predictions"], len(p.actions))
            self.assertEqual(stats["oracle_samples"], len(p.actions))
        self.assertEqual(env.steps, 0)
        self.assertEqual(sim.root(), sim.register(env.s))

    def test_height_is_required_for_xy_and_rechecked_for_xyz(self):
        p = flight220.make(218208, "forward", cls=Frozen)
        sim = p.boundary
        sim.env.begin()
        high = sim.env.s.copy()
        high[2] = 1.2
        h = sim.register(high)
        for axes in [(0, 1), (0, 1, 2)]:
            bank = TranslationCache(sim, axes)
            stats = Counter()
            bank.predict(sim.root(), p.actions, stats)
            targets = bank.predict(h, p.actions, stats)
            self.assertTrue(all(sim.event(t) == -1 for t in targets))
            self.assertEqual(stats["translated_predictions"], 17 if len(axes) == 3 else 0)

    def test_call_budget_and_interruption_do_not_publish_partial_cache(self):
        p = flight220.make(218208, "forward", cls=Frozen)
        sim = p.boundary
        e = sim.env
        e.begin()
        bank = TranslationCache(sim, p.translation_axes)
        start = e.calls
        e.ceiling = start + 5
        with self.assertRaises(Exhausted):
            bank.predict(sim.root(), p.actions, p.metrics)
        self.assertEqual(e.calls - start, 5)
        self.assertFalse(any(bank.entries.values()))
        e.ceiling += 17
        bank.predict(sim.root(), p.actions, p.metrics)
        self.assertEqual(e.calls - start, 22)
        x = e.s.copy()
        x[:3] += 0.1
        bank.predict(sim.register(x), p.actions, p.metrics)
        self.assertEqual(e.calls - start, 22)

    def test_deferred_scope_does_not_allocate_a_fine_only_bank(self):
        p = track()
        with self.assertRaises(ValueError):
            use_recursive_actions(p, translation_axes=(0,), translation_scope="future")
        use_recursive_actions(p, translation_axes=(0,), translation_scope="coarse")
        p.increment.predict(p, p.plan_root, p.actions)
        self.assertIsNone(p.increment.motion)
        self.assertEqual(p.metrics["translated_predictions"], 0)

    def test_scene_can_narrow_allowed_axes(self):
        p = flight220.make(218208, "forward", "xy", cls=Frozen)
        sim = p.boundary
        sim.env.begin()
        with patch.object(sim.env, "translation_axes", (0, 1)):
            bank = TranslationCache(sim, (0, 1))
            bank.predict(sim.root(), p.actions, p.metrics)
            with self.assertRaises(ValueError):
                TranslationCache(sim, (0, 1, 2))

    def test_full_flight_decision_matches_reference(self):
        p = flight219.make(218203, "forward", cls=Frozen)
        q = flight220.make(218203, "forward", cls=Frozen)
        self.assertEqual(p.translation_axes, ())
        self.assertEqual(q.translation_axes, (0, 1, 2))
        for v in (p, q):
            v.boundary.env.begin()
        a, b = p.plan(), q.plan()
        self.assertEqual(a.passes, b.passes)
        self.assertEqual(a.action, b.action)
        self.assertEqual(p.root_predictions, q.root_predictions)
        self.assertGreater(q.metrics["translated_predictions"], 0)
        self.assertEqual(
            p.boundary.env.calls - q.boundary.env.calls, q.metrics["translated_predictions"]
        )
        self.assertEqual(p.metrics["geometry_actions"], q.metrics["geometry_actions"])
        p.execute(a)
        q.execute(b)
        np.testing.assert_array_equal(p.boundary.env.s, q.boundary.env.s)
