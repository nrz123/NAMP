"""首次访问扩散。重复及剪枝质量只记账，不重新分配。"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from .graph import GOAL, REPEAT

if TYPE_CHECKING:
    from .planner import Planner


class ForwardChain:
    """细图边补点边扩散，已有图直接扩散。两种情况使用同一套首达和停止规则。"""

    def __init__(self, root):
        self.mass = {root: 1.0}
        self.layers = []
        self.arrivals = self.mass.copy()
        self.events = Counter()
        self.front = Counter()
        self.anchors = set()
        self.seen_unknown = set()
        self.mass_error = 0.0

    def _stop(self, target, weight, contribution, sources, new_unknown):
        """锚点、剪枝和图外质量停止传播。相同图外点只在首次到达层请求补点。"""
        repeated = target[0] == "unknown" and target[1] in self.seen_unknown
        event = REPEAT if repeated else target
        if target[0] == "unknown" and not repeated:
            new_unknown.add(target[1])
        if not sources:
            self.events[event] += contribution
            return
        classified = 0.0
        for handle, share in sources.items():
            part = weight * share
            classified += part
            self.events[event] += part
            if not repeated:
                self.front[handle] += part
        if contribution - classified > 1e-12:
            self.events[event] += contribution - classified

    def _edges(self, graph, selected):
        """每条边只做一次坐标还原和概率乘法。"""
        if hasattr(graph, "products_for") and graph.source_exp is not None:
            for i, weight in self.mass.items():
                j = int(selected[i])
                for edge in graph.products_for(i, j, weight):
                    if edge[1] == GOAL and edge[3] > 0:
                        self.anchors.update(graph.rows[i][j].anchors)
                    yield edge
            return
        for i, weight in self.mass.items():
            row = graph.rows[i][selected[i]]
            for edge, probability in row.prob.items():
                target = graph.resolve(i, edge[0])
                contribution = weight * probability
                if target == GOAL and contribution > 0:
                    self.anchors.update(row.anchors)
                yield i, target, weight, contribution, row.front.get(edge, {})

    def advance(self, graph, selected, admit=None):
        """保存本层并生成下一层。只有细图在增长时才交给 admit 选择新格点。"""
        # 每层结束时换一个新字典，已保存的层不会随下一步变化。
        self.layers.append(self.mass)
        if hasattr(graph, "advance_matrix"):
            graph.advance_matrix(self, selected, admit)
            self._check_mass()
            return
        edges = self._edges(graph, selected)
        if hasattr(graph, "regions"):
            edges = graph.regions.absorb(graph, self, edges)
        if admit is not None:
            # 仅增长中的细图需要暂存本层边。先按预算补点，再按原转移次序合并概率。
            edges = list(edges)
            added = admit(graph, edges)
        else:
            added = {}

        following = Counter()
        new_unknown = set()
        for _, target, weight, contribution, sources in edges:
            kind, key = target
            # 已知目标用图内编号，新加入的目标由坐标查编号。终止事件没有下一层编号。
            j = key if kind == "known" else added.get(key)
            if j is None:
                self._stop(target, weight, contribution, sources, new_unknown)
            elif j in self.arrivals:
                self.events[REPEAT] += contribution
            else:
                # 同层其他分支仍能到达 j。整层结束后才把 j 记入首达表。
                following[j] += contribution
                for handle, share in sources.items():
                    self.front[handle] += weight * share
        self.seen_unknown.update(new_unknown)
        self.arrivals.update(following)
        self.mass = dict(following)
        self._check_mass()

    def _check_mass(self):
        error = abs(sum(self.mass.values()) + sum(self.events.values()) - 1)
        self.mass_error = max(self.mass_error, error)

    def save(self, planner, graph, selected):
        """缓存完整链。达到深度上限时，末层仅被到达，不参与本轮逆序回传。"""
        if self.mass_error > 1e-9:
            raise AssertionError("diffusion mass with stopped mass")
        paths = [tuple(layer) for layer in self.layers]
        result = dict(
            root=graph.root,
            layers=[*self.layers, self.mass] if self.mass else self.layers,
            paths=paths,
            arrivals=self.arrivals,
            front=self.front,
            events=self.events,
            anchors=self.anchors,
            mass_error=self.mass_error,
            selected=selected,
        )
        planner.metrics["diffusions"] += 1
        planner.metrics["chain_expanded_nodes"] += sum(map(len, paths))
        planner.chain_cache[graph, tuple(selected)] = result
        return result


def diffuse(planner: Planner, graph):
    """同一次完整迭代内，图和所选动作都没变时复用已保存的链。"""
    selected = graph.plan_select()
    cached = planner.chain_cache.get((graph, tuple(selected)))
    if cached is not None:
        planner.metrics["chain_cache_hits"] += 1
        return cached

    if hasattr(graph, "resume"):
        return graph.resume(planner, selected)
    chain = ForwardChain(graph.root)
    for _ in range(planner.c.depth):
        if not chain.mass:
            break
        chain.advance(graph, selected)
    return chain.save(planner, graph, selected)
