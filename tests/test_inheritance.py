"""逐轮搜索、多尺度坐标与防止重复传值的独立小例子。"""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from namp import Config, feedback, search
from namp.coordinates import project
from namp.graph import GOAL, Model, Row, discounted_coefficients, move
from namp.inheritance import MultiscaleMemory, geometry, next_offset, overlaps
from namp.planner import Planner
from namp.policy import root_missing
from scenarios.tanks import Dual


def row(j, edge):
    law = {(edge, 1): 1.0}
    return Row((j,), law, discounted_coefficients(law, 0.9), 0.0, {}, set(), law)


class GeometryTest(unittest.TestCase):
    def test_rounding_path_is_part_of_key(self):
        for exps in ([(0, 0), (2, 0), (2, 2)], [(0, 0), (1, 1), (2, 2)]):
            offset = (0, 0)
            for a, b in zip(exps, exps[1:]):
                offset = next_offset(offset, a, b)
            for x in range(-30, 31):
                p = (x, 2 * x - 1)
                q = p
                for a, b in zip(exps, exps[1:]):
                    q = project(q, a, b)
                self.assertEqual(q, tuple((v + s) // 4 for v, s in zip(p, offset)))
        self.assertNotEqual(next_offset((0, 0), (0, 0), (2, 2)), offset)

    def test_non_nested_and_negative(self):
        src = ((2, 1), (1, 0))
        dst = ((1, 2), (0, 1))
        keys = {(-1, -1): 0.2, (-1, -2): 0.7, (-1, -3): 0.9}
        self.assertEqual(dict(overlaps(dst, (-2, -1), src, keys)), {(-1, -2): 1, (-1, -3): 1})
        mem = MultiscaleMemory()
        mem.local[src] = keys
        mem.evidence[src] = {k: 1 for k in keys}
        mem.begin()
        self.assertAlmostEqual(mem.project(dst, (-2, -1))[0], 0.8)
        mem.evidence[src][(-1, -2)] = 0
        # 一半覆盖恰好允许。把目标高度再翻倍，覆盖仅四分之一。
        self.assertAlmostEqual(mem.project(dst, (-2, -1))[0], 0.9)
        self.assertIsNone(mem.project(((1, 4), (0, 1)), (-2, -1)))

    def test_only_one_partition_and_mass_weight(self):
        mem = MultiscaleMemory()
        fine = ((1,), (0,))
        mid = ((2,), (1,))
        coarse = ((4,), (2,))
        mem.local = {mid: {(0,): -3.0}, fine: {(0,): 0.2, (1,): 0.6}}
        mem.evidence = {mid: {(0,): 50}, fine: {(0,): 1, (1,): 1}}
        mem.begin()
        mem.mass = {(0,): 0.75, (1,): 0.25}
        v, source = mem.project(coarse, (0,))
        self.assertEqual(source, fine)
        self.assertAlmostEqual(v, 0.3, places=5)


class MemoryTest(unittest.TestCase):
    def test_hint_can_guide_but_cannot_assign_or_recirculate(self):
        p = SimpleNamespace(value_cache={}, metrics=Counter(), c=Config())
        m = MultiscaleMemory()
        src = ((1,), (0,))
        m.local[src] = {(2,): 0.8}
        m.evidence[src] = {(2,): 1}
        m.begin()
        rows = [[row(0, move((0,), (2,))), row(1, move((0,), (1,)))], [row(0, GOAL)]]
        graph = Model([[0], [1]], rows, (1,), [(0,), (1,)])
        graph.offset = (1,)
        m.attach(p, graph)
        self.assertEqual(graph.plan_select()[0], 1)
        self.assertEqual(root_missing(graph), [1, 1])
        self.assertFalse(graph.assigned(1))
        backed = m.prepare(p, graph, {"paths": [(0,)]}, Counter())
        self.assertEqual(graph.plan_select()[0], 0)
        self.assertEqual(m.local[geometry(graph)], {(0,): 0.0})
        graph.store[(0,)] = 0.1
        graph.store[(1,)] = 0.99
        m.commit(p, graph, backed)
        self.assertNotIn((1,), graph.store)
        self.assertEqual(m.local[geometry(graph)][(0,)], 0.0)
        self.assertTrue(graph.assigned(0))

    def test_all_iterations_and_targeted_pair(self):
        p = Planner(Dual(435100), Config(max_exp=6))
        p.branch = 3
        shadow = feedback.fork(p)
        with (
            patch.object(p.C, "prior", wraps=p.C.prior) as prior,
            patch.object(search, "choose_direction", wraps=search.choose_direction) as choose,
        ):
            d = p.plan()
        self.assertEqual(prior.call_count, 6)
        self.assertEqual(choose.call_count, 6)
        self.assertEqual(len(d.credits), 6)
        self.assertTrue(all(s["search"] and s["priors"] == 2 for s in d.passes))
        for call in choose.call_args_list[::2]:
            self.assertTrue(np.all(call.args[1].exp == 0))
        p.execute(d)
        pair = feedback.compare(p, shadow, d, 1)
        self.assertEqual((pair["iteration"], pair["level"]), (2, 1))
        self.assertEqual(sum(float(n.visits.sum()) for n in p.tree.values()), 2)
        self.assertEqual(len(p.C.updates), int(pair["advantage"] != 0))

    def test_identical_reselected_paths_are_legal(self):
        p = Planner(Dual(435100), Config(max_exp=1, max_scales=2))
        d = p.plan()
        self.assertEqual(p.metrics["direction_searches"], len(d.passes))
        self.assertEqual(p.metrics["prior_calls"], len(d.passes))
        self.assertGreater(p.metrics["exact_reuses"], 0)
