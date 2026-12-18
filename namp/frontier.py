"""把粗层前沿请求逐层回溯到细层，在预算内补点并重建。"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING

import numpy as np

from . import abstraction, fine
from .graph import ChildEdge

if TYPE_CHECKING:
    from .planner import Planner


def descend_frontier(levels, front):
    """Route a coarse request back through discrete child edge IDs.
    Raw witness handles are resolved ONLY at the fine planner boundary.
    No raw data returns to any coarse model.
    """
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
                requests[handle] += m * weight / probability
        masses = requests
    return masses


def rebuild_path(planner, finest, scales):
    """固定格长序列。逐层读取当前下层所选的抽象行为。"""
    levels = [finest]
    for scale in scales:
        levels.append(abstraction.abstract_model(planner, levels[-1].law_view(), scale))
    return levels


def _new_witnesses(planner, active, resolved):
    known = {planner.point(key, planner._fine_exp) for key in active}
    buckets = defaultdict(Counter)
    ranking = Counter()
    for handle, weight in resolved.items():
        point = planner.point(handle, planner._fine_exp)
        if point in known or planner.event(handle):
            continue
        buckets[point][handle] += weight
        ranking[point] += weight
    chosen = ranking.most_common(planner.point_budget - len(known))
    if chosen:
        planner.metrics["coarse_frontier_added"] += len(chosen)
    return [
        handle
        for point, _ in chosen
        for handle, _ in buckets[point].most_common(planner.c.point_witnesses)
    ]


def expand(planner: Planner, active, levels, root):
    if len(levels) < 2 or planner.point_count(active) >= planner.point_budget:
        return levels

    resolved = Counter()
    for index, graph in enumerate(levels[1:], start=1):
        chain = planner.diffusion(graph, graph.scores(), root)
        if not chain["front"]:
            continue
        ranked = chain["front"]
        # 只取跨尺度的最高请求分数，不能把它加进正式概率行。
        for key, score in descend_frontier(levels[: index + 1], ranked).items():
            resolved[key] = max(resolved[key], score)

    if not resolved:
        return levels
    additions = _new_witnesses(planner, active, resolved)
    if not additions:
        return levels
    active.extend(additions)
    finest = fine.model(planner, active, np.zeros(planner.d, int))
    return rebuild_path(planner, finest, [level.exp for level in levels[1:]])
