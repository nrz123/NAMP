"""首次访问扩散。重复及剪枝质量只记账，不重新分配。"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from .graph import GOAL, REPEAT

if TYPE_CHECKING:
    from .planner import Planner


def _record_stop(events, target, weight, mass, sources, seen_unknown, new_unknown, *, front):
    """同层抵达先累计，层末才更新 seen。"""
    repeated = target[0] == "unknown" and target[1] in seen_unknown
    event = REPEAT if repeated else target
    if not sources:
        events[event] += mass
        if target[0] == "unknown" and not repeated:
            new_unknown.add(target[1])
        return
    classified = 0.0
    for handle, source_weight in sources.items():
        part = weight * source_weight
        classified += part
        events[event] += part
        if not repeated:
            new_unknown.add(target[1])
            front[handle] += part
    if mass - classified > 1e-12:
        events[event] += mass - classified


def diffuse(planner: Planner, graph):
    """每层先合并再判重。缓存仅在同一次完整迭代内复用。"""
    selected = graph.plan_select()
    cache_key = (graph, tuple(selected))
    if cache_key in planner.chain_cache:
        planner.metrics["chain_cache_hits"] += 1
        return planner.chain_cache[cache_key]

    mass = {graph.root: 1.0}
    arrivals = mass.copy()
    events = Counter()
    front = Counter()
    anchors = set()
    paths = []
    mass_error = 0.0
    seen_unknown = set()
    for _ in range(planner.c.depth):
        if not mass:
            break
        arrivals_next = Counter()
        new_unknown = set()
        paths.append(tuple(mass))
        for i, weight in mass.items():
            row = graph.rows[i][selected[i]]
            for (key, duration), probability in row.prob.items():
                target = graph.resolve(i, key)
                contribution = weight * probability
                if target[0] == "known":
                    destination = target[1]
                    if destination in arrivals:
                        events[REPEAT] += contribution
                        continue
                    arrivals_next[destination] += contribution
                    for handle, source_weight in row.front.get((key, duration), {}).items():
                        front[handle] += weight * source_weight
                else:
                    _record_stop(
                        events,
                        target,
                        weight,
                        contribution,
                        row.front.get((key, duration)),
                        seen_unknown,
                        new_unknown,
                        front=front,
                    )
                    if target == GOAL and contribution > 0:
                        anchors.update(row.anchors)
        seen_unknown.update(new_unknown)
        arrivals.update(arrivals_next)
        mass = dict(arrivals_next)
        mass_error = max(mass_error, abs(sum(mass.values()) + sum(events.values()) - 1))
    planner.metrics["diffusions"] += 1
    planner.metrics["chain_expanded_nodes"] += sum(map(len, paths))
    if mass_error > 1e-9:
        raise AssertionError("diffusion mass with stopped mass")
    result = dict(
        root=graph.root,
        arrivals=arrivals,
        front=front,
        events=events,
        anchors=anchors,
        mass_error=mass_error,
        selected=selected,
        paths=paths,
    )
    planner.chain_cache[cache_key] = result
    return result
