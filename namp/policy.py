"""规划奖励与真实执行分开处理。只对正式前向链的展开计数。"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .coordinates import project, shift
from .graph import FAIL, event_of


def event_mass(law, event):
    return sum(w for (label, _), w in law.items() if event_of(label) == event)


def bind_bonus(planner, graph):
    """以本轮之前的访问计数为准。重复试算、方向搜索和时间审计不增加次数。"""
    cfg = planner.c
    # 发现的正锚点越少，探索新区域的奖励越大。已经多次展开过的目标还会按访问次数降权。
    beta = cfg.beta_min + (cfg.beta_max - cfg.beta_min) * math.exp(
        -cfg.anchor_rate * len(planner.branch_anchors)
    )
    visits = planner.visits[graph.cache_key]
    if getattr(graph, "refresh", None) is not None:
        graph.refresh_bonus(beta, visits)
        return
    bonus = np.zeros_like(graph.b)
    for i, rows in enumerate(graph.rows):
        for j, row in enumerate(rows):
            for (label, _), mass in row.prob.items():
                if event_of(label) is not None or not any(label[1]):
                    continue
                target = shift(graph.points[i], label[1])
                if hasattr(graph, "regions") and graph.regions.anchor(target) is not None:
                    continue
                target_id = graph.point_ix.get(target)
                if target_id is not None and graph.dead(target_id):
                    continue
                bonus[i, j] += beta * mass / math.sqrt(1 + visits[target])
    graph.bonus = bonus


def commit_visits(planner, passes):
    for graph, chain in passes:
        visits = planner.visits[graph.cache_key]
        for layer in chain["paths"]:
            visits.update(graph.points[i] for i in layer)
        planner.branch_anchors.update(chain["anchors"])


def execution_choice(planner, graph, index, scores, best):
    """仅在真实停滞、缺少正信号且预估风险和价值损失有界时打破贪心。"""
    cfg = planner.c
    if (
        # 这些条件中任一成立就保留最高 Q 动作。只有持续停滞且缺少正信号时才考虑脱困。
        planner.stalls < cfg.stall_steps
        or planner.branch_anchors
        or scores[best] > 0
        or graph.bonus is None
    ):
        return best
    candidates = []
    for j, row in enumerate(graph.rows[index]):
        # 先限制能牺牲多少 Q，再排除没有探索收益或任一组样本失败风险过高的行为。
        if scores[j] < scores[best] - cfg.escape_regret:
            continue
        if graph.bonus[index, j] <= 0:
            continue
        if (
            max(event_mass(law, FAIL) for law in (row.prob, row.validation or {}))
            > cfg.escape_fail
        ):
            continue
        candidates.append(j)
    return max(candidates, key=lambda j: scores[j] + graph.bonus[index, j], default=best)


def observed_counts(planner, levels):
    """仅在回归阶段统计真实源点次数，逐级按相邻几何投影汇总。"""
    result = [planner.observations]
    for child, parent in zip(levels, levels[1:]):
        counts = Counter()
        for point, count in result[-1].items():
            # 多个细格点可对应同一个粗格点。相加的是来自真实轨迹的出发证据次数。
            counts[project(point, child.exp, parent.exp)] += count
        result.append(counts)
    return result


def covered(store, point):
    if hasattr(store, "covered"):
        return store.covered(point)
    return point in store


def unassigned_mass(graph, index, row, *, require_local=False):
    """普通后继按坐标查持久表。显式零值、锚点和已停止的质量不计入。"""
    total = 0.0
    for (label, _), mass in row.prob.items():
        kind, dst = graph.resolve(index, label)
        # 已在图中的点也可能没写过 V。图外点则可能在上次迭代有值，两种情况都要查。
        if kind == "known":
            if graph.dead(dst):
                continue
            if require_local:
                if not covered(graph.store, graph.points[dst]):
                    total += mass
            elif not graph.assigned(dst):
                total += mass
        elif kind == "unknown":
            if not (covered(graph.store, dst) if require_local else dst in graph.store):
                total += mass
    return total


def root_missing(graph):
    """每个根动作仍缺少后继价值的概率质量。已写入的 0 也算覆盖。"""
    return [unassigned_mass(graph, graph.root, row) for row in graph.rows[graph.root]]


def root_pending(graph):
    """Local backups still needed, independently of numerical value availability."""
    return [
        unassigned_mass(graph, graph.root, row, require_local=True)
        for row in graph.rows[graph.root]
    ]


def next_root_action(graph, missing, representatives, attempts):
    """优先补代表动作，再补拟合动作。预算紧张时避免反复选择同一条未覆盖分支。"""
    rows = graph.rows[graph.root]
    scores = graph.scores(graph.root)
    pending = [j for j, mass in enumerate(missing) if mass > 0]
    if not pending:
        return None

    def priority(j):
        return (j < representatives, -attempts[rows[j].action], missing[j], scores[j])

    return rows[max(pending, key=priority)].action


def verify_execution(planner, graph, index, scores, chosen):
    """优先复核原选择，再按 Q 降序找可行见证。未知后继查两步，场景可为已赋值后继加查一步。
    不改链、访问计数或价值。第二步只枚举代表动作，无见证不等于无连续解。
    """
    rows = graph.rows[index]
    unknown = unassigned_mass(graph, index, rows[chosen], require_local=True)
    log = dict(original=rows[chosen].action, unknown=unknown, checks=[], calls=0)
    if not planner.c.verify_unknown:
        return chosen, log

    sim = planner.boundary
    # 确定性环境可以要求在已赋值时也核对当前连续状态的一步后继。
    # 只排除当步越界，保留 Q 顺序。原有未知后继的两步复核逻辑不变。
    immediate = not unknown
    if immediate and not getattr(sim.env, "verify_immediate", False):
        return chosen, log
    remaining = sim.env.limit - sim.env.steps
    start = sim.env.calls
    # 先查原动作，再按 Q 从高到低查其他动作。只改将执行的选择，候选 Q 保持原样。
    ranking = sorted(range(len(rows)), key=lambda j: (j != chosen, -scores[j]))
    fallback = None
    for j in ranking:
        if getattr(graph, "filter_self_loops", False) and rows[j].stopped:
            continue
        target = sim.transition(planner.plan_root, rows[j].action)
        event = sim.event(target)
        if event < 0:
            log["checks"].append([j, "fail_now"])
            continue
        if fallback is None:
            fallback = j
        if immediate:
            log["checks"].append([j, "safe_now"])
            break
        if event > 0 or remaining == 1:
            log["checks"].append([j, "terminal_ok"])
            break
        # 第一步只做试算。只要找到一个下一步仍安全的代表动作，就接受当前候选。
        # 这个第二步动作不会自动执行，下一次决策还要以新的真实状态重新规划。
        if any(sim.event(sim.transition(target, a)) >= 0 for a in planner.actions):
            log["checks"].append([j, "witness"])
            break
        log["checks"].append([j, "no_witness"])
    else:
        # 所有候选都缺少两步见证时，优先用第一个当步安全的动作。全部立即失败才保留原选。
        j = chosen if fallback is None else fallback
        planner.metrics["verification_fallbacks"] += 1

    if immediate:
        planner.metrics["immediate_checks"] += 1
        planner.metrics["immediate_changes"] += int(j != chosen)
        planner.metrics["all_failed_now"] += int(fallback is None)
    log["calls"] = sim.env.calls - start
    planner.metrics["verified_decisions"] += 1
    planner.metrics["verification_calls"] += log["calls"]
    planner.metrics["changed_decisions"] += int(j != chosen)
    return j, log
