"""中间锚点只奖励有证据的到达边，不改变终止判定或转移质量。"""

import unittest
from unittest.mock import patch

from namp import Config, Environment, fine
from namp.abstraction import abstract_model
from namp.graph import DEAD, FAIL, move
from namp.planner import Planner


class Corridor(Environment):
    actions = [[0]]
    limit = 5

    def initial(self, rng):
        return [0]

    def transition(self, state, action):
        return state + 1

    def event(self, state):
        return int(state[0] >= 5)

    def score(self, state):
        return state[0] / 5

    def waypoint_reward(self, state):
        return 0.3 if state[0] == 2 else 0.0


class WaypointTest(unittest.TestCase):
    def setUp(self):
        self.p = Planner(Corridor(1), Config(effect=0, layer_decay=0.8, fit=False))

    def test_partial_arrival_keeps_continuation_and_failure(self):
        p = self.p
        sim = p.boundary
        src, center, off = [sim.register([x]) for x in (0, 2, 2.1)]
        self.assertEqual(sim.point(center), sim.point(off))
        edge = move(sim.point(src), sim.point(center)), 1
        failure = (FAIL, 1)
        law = {edge: 0.75, failure: 0.25}
        # 两次居中、一次同格未命中、一次失败。验证组不计入奖励。
        estimate = ([center, center, off, off], [edge] * 3 + [failure], law, law)
        with patch.object(fine.sampling, "estimate", return_value=estimate):
            graph = fine.model(p, [src])
        row = graph.rows[0][0]
        self.assertEqual(row.prob, law)
        self.assertFalse(row.anchors)
        self.assertAlmostEqual(sum(row.front[edge].values()), 0.75)
        graph.store[sim.point(center)] = 0.4
        expected = 0.8 * (0.5 * 0.3 + 0.75 * 0.4 - 0.25)
        self.assertAlmostEqual(graph.scores(0)[0], expected)
        coarse = abstract_model(p, graph.law_view(), [1])
        self.assertAlmostEqual(coarse.b[0, 0], 0.8 * (0.5 * 0.3 - 0.25))
        self.assertTrue(coarse.rows[1][0].inferred)
        self.assertFalse(coarse.rows[1][0].rewards)

    def test_dropped_self_loop_has_no_credit(self):
        p = self.p
        sim = p.boundary
        src, dst = sim.register([0]), sim.register([2])
        edge = move(sim.point(src), sim.point(dst)), 1
        law = {edge: 1.0}
        with patch.object(fine.sampling, "estimate", return_value=([dst], [edge], law, law)):
            graph = fine.model(p, [src])
        self.assertAlmostEqual(graph.b[0, 0], 0.8 * 0.3)
        coarse = abstract_model(p, graph.law_view(), [8])
        self.assertEqual(coarse.rows[0][0].prob, {(DEAD, 1): 1.0})
        self.assertEqual(coarse.scores(0)[0], 0.0)
