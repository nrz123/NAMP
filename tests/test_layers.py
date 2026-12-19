"""逐层概率、补点排序和最终链的复用条件。"""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from namp import Config, fine
from namp.diffusion import diffuse
from namp.graph import FAIL, GOAL, REPEAT, Row, discounted_coefficients, move


def row(source, targets):
    """用整数坐标兼作连续样本编号，每条普通边提供一个补点样本。"""
    law, front = {}, {}
    for target, probability in targets.items():
        if isinstance(target, int):
            edge = (move((source,), (target,)), 1)
            front[edge] = {target: probability}
        else:
            edge = (target, 1)
        law[edge] = probability
    return Row((0,), law, discounted_coefficients(law, 0.9), 0, front, {7}, law)


def planner(**options):
    return SimpleNamespace(
        c=Config(fit=False, **options),
        boundary=SimpleNamespace(point=lambda k: (k,)),
        actions=[(0,)],
        fine_exp=(0,),
        attach_values=lambda graph: graph,
        metrics=Counter(),
        chain_cache={},
    )


def build(p, transitions):
    rows = [row(i, targets) for i, targets in enumerate(transitions)]
    with patch.object(fine, "_cached_row", side_effect=lambda _, k, a: rows[k]):
        return fine.build(p, 0)


class LayerTest(unittest.TestCase):
    def test_merge_anchor_repeat_and_reuse(self):
        p = planner()
        _, graph, chain = build(p, [{1: 0.25, 2: 0.5, GOAL: 0.25}, {3: 1}, {3: 1}, {0: 1}])
        # 先遇到坐标 1，但坐标 2 概率更大，先获图内编号 1。
        self.assertEqual(graph.points, [(0,), (2,), (1,), (3,)])
        self.assertEqual(chain["layers"], [{0: 1}, {2: 0.25, 1: 0.5}, {3: 0.75}])
        self.assertEqual(chain["paths"], [(0,), (2, 1), (3,)])
        self.assertEqual(chain["events"], {GOAL: 0.25, REPEAT: 0.75})
        self.assertEqual(chain["anchors"], {7})
        self.assertEqual(p.metrics["fine_chain_reuses"], 1)
        self.assertIs(diffuse(p, graph), chain)
        self.assertEqual(p.metrics["diffusions"], 1)
        # 清掉缓存后独立扩散一次，所有概率、来源、停止质量与回传顺序均应一致。
        p.chain_cache.clear()
        fresh = diffuse(p, graph)
        for key in ("layers", "paths", "arrivals", "events", "front", "anchors"):
            self.assertEqual(chain[key], fresh[key])

    def test_depth_limit_keeps_unexpanded_tail(self):
        p = planner(depth=1)
        _, _, chain = build(p, [{1: 0.75, FAIL: 0.25}, {2: 1}])
        self.assertEqual(chain["layers"], [{0: 1}, {1: 0.75}])
        self.assertEqual(chain["paths"], [(0,)])
        self.assertEqual(chain["arrivals"], {0: 1, 1: 0.75})
        self.assertEqual(chain["events"], {FAIL: 0.25})

    def test_budget_tie_preserves_admission_order(self):
        p = planner(budget=5, budget_cap=5)
        active, _, chain = build(
            p, [{1: 0.25, 2: 0.5, FAIL: 0.25}, {3: 1}, {4: 0.5, FAIL: 0.5}, {}, {FAIL: 1}]
        )
        self.assertEqual(active, [0, 2, 1, 4])
        self.assertEqual(chain["events"]["unknown", (3,)], 0.25)
        self.assertEqual(chain["mass_error"], 0)

    def test_late_admission_changes_first_arrival(self):
        # 预算初次只容纳 0 和 1，第二层扩容加入 2。最终图上从根即可直达 2。
        p = planner(budget=3, budget_cap=5)
        _, _, chain = build(p, [{1: 0.875, 2: 0.125}, {2: 1}, {FAIL: 1}])
        self.assertEqual(p.metrics["fine_chain_rebuilds"], 1)
        self.assertEqual(chain["layers"], [{0: 1}, {1: 0.875, 2: 0.125}])
        self.assertEqual(chain["events"], {REPEAT: 0.875, FAIL: 0.125})

    def test_changed_row_at_same_action_index(self):
        p = planner()
        # 模拟最终拟合替换同一个下标的转移行。旧链的锚点不能泄漏到最终链。
        with patch.object(
            fine, "_cached_row", side_effect=[row(0, {GOAL: 1}), row(0, {FAIL: 1})]
        ):
            _, graph, chain = fine.build(p, 0)
        self.assertEqual(p.metrics["fine_chain_rebuilds"], 1)
        self.assertEqual(chain["events"], {FAIL: 1})
        self.assertFalse(chain["anchors"])
        self.assertIs(diffuse(p, graph), chain)
