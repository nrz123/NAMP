"""独立检查根分支审计中的概率归属、刷新年龄与配对分母。"""

import unittest
from types import SimpleNamespace

import numpy as np

from benchmarks.root_audit import freshness, horizons, interval
from experiments.root_audit import ages, choose, follow
from namp.graph import FAIL


def row(a, *edges):
    return SimpleNamespace(action=(a,), prob={(label, 1): p for label, p in edges})


class RootAuditTest(unittest.TestCase):
    def test_first_switch_only(self):
        # 两条前缀汇合后再改选时，已在前一层改选的路径不能被重复计算。
        root = row(0, (("known", 1), 0.25), (("known", 2), 0.75))
        next_row = row(-1, (("known", 3), 1.0))
        other = row(1, (FAIL, 1.0))
        tail = row(0, (FAIL, 0.5), (("unknown", 4), 0.5))
        g = SimpleNamespace(
            root=0,
            points=[(i,) for i in range(4)],
            rows=[[root], [next_row, other], [next_row], [tail, other]],
            resolve=lambda i, k: k,
        )
        r = follow(g, dict(selected=[0] * 4, events={FAIL: 0.5}), {0: 0, 1: 1, 2: 0, 3: 1}, 0)
        self.assertEqual((r["kept"], r["first"], r["fail"], r["unknown"]), (0, 3, 0.5, 0.5))
        self.assertEqual(
            [(x["layer"], x["mass"]) for x in r["switches"]], [(2, 0.125), (3, 0.375)]
        )
        g.rows[1][1] = row(-0.999, (FAIL, 1.0))
        r = follow(g, dict(selected=[0] * 4, events={FAIL: 0.5}), {0: 0, 1: 1, 2: 0, 3: 0}, 0)
        self.assertEqual(r["kept"], 0.5)
        self.assertFalse(r["switches"])

    def test_ages_include_zero_and_prior_step(self):
        g = SimpleNamespace(
            root=0, points=[(0,), (1,)], store={(1,): 0.0, (2,): 0.3}, resolve=lambda i, k: k
        )
        r = row(1, (("known", 1), 0.5), (("unknown", (2,)), 0.5))
        r.validation = {(("unknown", (3,)), 1): 1.0}
        a = ages(g, r, {(1,): (12, 8), (2,): (7, 7)}, 12, 8)
        m = freshness(dict(ages=a))
        self.assertEqual(
            (m["missing"], m["fresh"], m["prior_step"], m["age_mass"]), (0.5, 0.25, 0.25, 1.25)
        )

    def test_branch_diagonal(self):
        def branch(a, b):
            return dict(logs=[dict(rows=[dict(score=a), dict(score=b)])])

        self.assertEqual(choose([branch(0.1, 0.99), branch(0.95, 0.2)], -1), 1)
        self.assertEqual(choose([branch(0.1, 0.99), branch(0.95, 0.1)], -1), 0)

    def test_horizon_bounds(self):
        env = SimpleNamespace(
            actions=[[0], [1]],
            limit=3,
            bounds=(0, 0),
            advance=lambda x, y, t, u, z: (u if t else 0, 0),
            event=lambda s: -int(s[0] > 0),
        )
        first, last = horizons(env)
        self.assertEqual(first[0, 0, 0], [2, 2])
        self.assertEqual(last[0, 0, 0], [None, None])
        self.assertEqual(last[0, 0, 2], [None, 1])

    def test_seed_pair(self):
        low, high = interval(
            [(1, 2), (1, -2), (3, 0)], [1, 2, 3], np.array([[0, 1, 1], [1, 1, 1], [0, 2, 2]])
        )
        self.assertEqual((low, high), (0, 0))
