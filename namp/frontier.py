"""把粗层前沿请求逐层回溯到细层，在预算内选出待补样本。"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING

from .diffusion import diffuse
from .graph import ChildEdge

if TYPE_CHECKING:
    from .planner import Planner


def descend_frontier(levels, front):
    """Route a coarse request back through discrete child edge IDs.
    Raw witness handles are resolved ONLY at the fine planner boundary.
    No raw data returns to any coarse model.
    """
    # 初始键是粗层引用的下层边。每下降一级就换成更细一级的来源，最后得到连续样本编号。
    if hasattr(levels[0], "advance_matrix"):
        from .propagation import descend

        return descend(levels, front)
    masses = Counter(front)
    for lower in reversed(levels[:-1]):
        requests = Counter()
        for edge, m in masses.items():
            if not isinstance(edge, ChildEdge):
                raise TypeError("non-discrete coarse frontier")
            row = lower.rows[edge.source][edge.row_id]
            key = (edge.label, edge.duration)
            probability = row.law.get(key, 0.0)
            if probability <= 0:
                raise AssertionError("unbacked child edge")
            front_map = row.front
            for handle, weight in front_map.get(key, {}).items():
                # 按来源在这条边中所占的比例分摊请求。例如质量 0.3 的边中某样本占 0.1，
                # 它会收到请求量 m 的三分之一。
                requests[handle] += m * weight / probability
        masses = requests
    return masses


def _new_witnesses(planner, known, resolved):
    buckets = defaultdict(Counter)
    ranking = Counter()
    for handle, weight in resolved.items():
        point = planner.boundary.point(handle)
        if point in known or planner.boundary.event(handle):
            continue
        buckets[point][handle] += weight
        ranking[point] += weight
    # 预算按新增格点计费。多个连续样本即使落在同一点，也只占一个格点名额。
    chosen = ranking.most_common(planner.point_budget - len(known))
    if chosen:
        planner.metrics["coarse_frontier_added"] += len(chosen)
    return [
        handle
        for point, _ in chosen
        for handle, _ in buckets[point].most_common(planner.c.point_witnesses)
    ]


def find_additions(planner: Planner, levels):
    if len(levels) < 2 or levels[0].n >= planner.point_budget:
        return []

    resolved = Counter()
    for index, graph in enumerate(levels[1:], start=1):
        chain = diffuse(planner, graph)
        if not chain["front"]:
            continue
        ranked = chain["front"]
        # 只取跨尺度的最高请求分数，不能把它加进正式概率行。
        for key, score in descend_frontier(levels[: index + 1], ranked).items():
            resolved[key] = max(resolved[key], score)

    return _new_witnesses(planner, levels[0].point_ix, resolved)
