"""执行复核不更新真实环境、不覆盖历史价值。"""
import unittest
from collections import Counter
from types import SimpleNamespace

from namp import Config
from namp.graph import DEAD, FAIL, UNKNOWN, Model, Row, move
from namp.policy import unassigned_mass, verify_execution


class Dynamics:
    def __init__(self, outcomes, remaining):
        self.env = SimpleNamespace(limit=remaining, steps=0, calls=0)
        self.outcomes = outcomes

    def transition(self, state, action):
        self.env.calls += 1
        return self.outcomes[state, action]

    def event(self, state):
        return {"failure": -1, "goal": 1}.get(state, 0)


def row(a, law):
    return Row((a,), law, {}, 0, {}, set(), {})


def graph():
    law = {(move((0,), (1,)), 1): 1.0}
    return Model([[0]], [[row(0, law), row(1, law)]], (0,), [(0,)])


class TestVerification(unittest.TestCase):
    def test_coverage(self):
        g = graph()
        law = {(move((0,), (1,)), 1): 0.3, (FAIL, 1): 0.1, (UNKNOWN, 1): 0.2,
               (DEAD, 1): 0.15, (move((0,), (0,)), 1): 0.25}
        self.assertAlmostEqual(unassigned_mass(g, 0, row(0, law)), 0.55)
        g.store[(1,)] = 0.0
        self.assertEqual(unassigned_mass(g, 0, row(0, law)), 0.25)
        g.assign(0, 0.0, 0.5)
        self.assertEqual(unassigned_mass(g, 0, row(0, law)), 0)

    def choose(self, outcomes, remaining=3, known=False, enabled=True):
        sim = Dynamics(outcomes, remaining)
        p = SimpleNamespace(c=Config(verify_unknown=enabled), metrics=Counter(),
                            plan_root="root", boundary=sim, actions=[(0,), (1,)])
        g = graph()
        if known:
            g.store[(1,)] = 0.0
        original = dict(g.store)
        choice, log = verify_execution(p, g, 0, [0, -0.2], 0)
        self.assertEqual(g.store, original)
        self.assertEqual(sim.env.steps, 0)
        self.assertEqual(sim.env.calls, log["calls"])
        self.assertEqual(p.metrics["verification_calls"], log["calls"])
        return choice, log["calls"]

    def test_two_step_alternative(self):
        grid = {("root", (0,)): "a", ("root", (1,)): "b",
                ("a", (0,)): "failure", ("a", (1,)): "failure",
                ("b", (0,)): "safe"}
        self.assertEqual(self.choose(grid), (1, 5))
        self.assertEqual(self.choose(grid, remaining=1), (0, 1))

    def test_known_zero_or_disabled(self):
        self.assertEqual(self.choose({}, known=True), (0, 0))
        self.assertEqual(self.choose({}, enabled=False), (0, 0))

    def test_goal_and_immediate_failure(self):
        self.assertEqual(self.choose({("root", (0,)): "goal"}), (0, 1))
        grid = {("root", (0,)): "failure", ("root", (1,)): "safe"}
        self.assertEqual(self.choose(grid, remaining=1), (1, 2))

    def test_fallback(self):
        grid = {("root", (0,)): "failure", ("root", (1,)): "failure"}
        self.assertEqual(self.choose(grid), (0, 2))
        grid.update({("root", (1,)): "b", ("b", (0,)): "failure", ("b", (1,)): "failure"})
        self.assertEqual(self.choose(grid), (1, 4))

    def test_no_exact_claim_for_b(self):
        with self.assertRaises(ValueError):
            Config(use_b=True, verify_unknown=True)
