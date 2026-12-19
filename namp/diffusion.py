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
    # 每个格点先选一个行为，selected[i] 是第 i 个点在 graph.rows[i] 中的局部下标。
    selected = graph.plan_select()
    cache_key = (graph, tuple(selected))
    if cache_key in planner.chain_cache:
        planner.metrics["chain_cache_hits"] += 1
        return planner.chain_cache[cache_key]

    # mass 只含当前层。arrivals 累计每个点第一次被到达时的质量，供 C 网络读取。
    # 不同点可能位于同一路径的不同深度，因此 arrivals 的总和可以超过 1。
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
        # paths 按扩散深度保存本层要展开的点。价值回传会按相反顺序遍历它们。
        paths.append(tuple(mass))
        for i, weight in mass.items():
            row = graph.rows[i][selected[i]]
            for (key, duration), probability in row.prob.items():
                target = graph.resolve(i, key)
                contribution = weight * probability
                if target[0] == "known":
                    destination = target[1]
                    # 到达过的点停止扩散，避免周期路径无限重复。同一层刚到的点暂未写入 arrivals。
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
                    # 正锚点的编号用于探索奖励。失败质量已由 _record_stop 记入 events。
                    if target == GOAL and contribution > 0:
                        anchors.update(row.anchors)
        seen_unknown.update(new_unknown)
        # 等本层所有来源都加完，再登记首达概率。停止质量留在 events，存活分支不重新归一化。
        arrivals.update(arrivals_next)
        mass = dict(arrivals_next)
        # 守恒检查只看下一层仍可传播的质量与累计停止质量，两者之和应为 1。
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
