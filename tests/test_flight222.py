from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from experiments import flight221, flight222
from experiments.flight_training import Frozen
from namp.conditional import ConditionalGraph, GroupFrontier
from namp.diffusion import ForwardChain
from namp.graph import GOAL, REPEAT
from namp.propagation import Frontier


def point(x, v, r):
    return (x, 0, 0, r, 0, 0, v, 0, 0, 0, 0, 0)


class TestGrouped(TestCase):
    def test_conditionals_and_shared_vertices(self):
        graph = SimpleNamespace(points=[point(0, 0, 0)])
        f = ConditionalGraph()
        destinations = [point(1, 2, 1), point(1, 2, 2), point(1, 4, 2), point(-1, 3, 1)]
        columns = [f.route(graph, ("unknown", q)) for q in destinations]
        columns.extend([f.route(graph, ("unknown", destinations[0])), f.route(graph, GOAL)])
        m = f.scatter(columns, [0.1, 0.2, 0.15, 0.3, 0.05, 0.2])
        self.assertEqual(
            (len(f.x), len(f.v), len(f.r), len(f.xv), len(f.links)), (2, 3, 2, 3, 4)
        )
        self.assertAlmostEqual(sum(f.mr), 0.8)
        self.assertAlmostEqual(sum(f.mv), 0.8)
        self.assertAlmostEqual(sum(f.mx), 0.8)
        for j in range(4):
            self.assertAlmostEqual(np.prod(f.factors(j)), m[j])
        self.assertNotIn(("unknown", point(-1, 2, 2)), f.leaves)
        np.testing.assert_allclose(f.factors(1), [0.5, 0.7, 0.2 / 0.35])

    def test_no_recombination_or_renormalization(self):
        p, q, r = point(0, 0, 1), point(0, 0, 2), point(0, 1, 1)
        targets = [
            (("known", 0), 0.1, None, None),
            (("unknown", p), 0.2, {4: 0.2}, None),
            (("unknown", q), 0.3, {5: 0.3}, None),
            (("unknown", r), 0.25, {6: 0.25}, None),
            (GOAL, 0.15, None, 42),
        ]
        graph = SimpleNamespace(
            points=[point(0, 0, 0)],
            transitions=lambda i, j: targets,
            forward_row=lambda i, j: None,
            group_stats=Counter(),
            limited=True,
        )
        chain = ForwardChain(0)
        ref = Frontier(graph, chain, [0])
        f = GroupFrontier(graph, chain, [0])
        np.testing.assert_array_equal(f.mass, ref.mass)
        arrivals, _ = f.admissions()
        self.assertEqual(set(arrivals), {q, r})
        f.propagate(chain, {q: 1, r: 2})
        self.assertEqual(chain.mass, {1: 0.3, 2: 0.25})
        self.assertEqual(chain.events[GOAL], 0.15)
        self.assertEqual(chain.events[REPEAT], 0.1)
        self.assertEqual(chain.events["unknown", p], 0.2)
        self.assertAlmostEqual(sum(chain.mass.values()) + sum(chain.events.values()), 1)
        self.assertEqual(chain.anchors, {42})

    def test_full_plans(self):
        actions = []
        for arm in flight222.ARMS:
            p = flight222.make(220201, "forward", arm, Frozen)
            self.assertEqual(p.c, flight221.config("split"))
            self.assertTrue(p.filter_self_loops and p.limit_by_span)
            p.boundary.env.begin()
            d = p.plan()
            actions.append((d.action, d.passes, p.boundary.env.calls))
            if arm != "split":
                self.assertGreater(p.metrics["triple_links"], 0)
            if arm == "limited":
                self.assertGreater(p.metrics["conditional_skipped"], 0)
            else:
                self.assertEqual(p.metrics["conditional_skipped"], 0)
        self.assertEqual(actions[0], actions[1])
        self.assertGreater(len(actions[0][1][0]["nodes"]), 1)

    def test_seed_isolation(self):
        self.assertFalse(set(flight221.TEST) & set(flight222.TEST))
        for g in "ab":
            self.assertFalse(set(flight222.TEST) & {s for s, t in flight222.study.tasks(g)})
