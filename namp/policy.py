"""规划奖励与真实执行分开处理。只对正式前向链的展开计数。"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .coordinates import shift
from .graph import FAIL, event_of


def event_mass(law, event):
    return sum(w for (label, _), w in law.items() if event_of(label) == event)


def bind_bonus(planner, graph):
    """以本轮之前的访问计数为准。重复试算、方向搜索和时间审计不增加次数。"""
    cfg = planner.c
    beta = cfg.beta_min + (cfg.beta_max - cfg.beta_min) * math.exp(
        -cfg.anchor_rate * len(planner.branch_anchors)
    )
    visits = planner.visits[tuple(graph.exp)]
    bonus = np.zeros_like(graph.b)
    for i, rows in enumerate(graph.rows):
        for j, row in enumerate(rows):
            for (label, _), mass in row.prob.items():
                if event_of(label) is not None or not any(label[1]):
                    continue
                target = shift(graph.points[i], label[1])
                target_id = graph.point_ix.get(target)
                if target_id is not None and graph.dead(target_id):
                    continue
                bonus[i, j] += beta * mass / math.sqrt(1 + visits[target])
    graph.bonus = bonus


def commit_visits(planner, passes):
    for graph, chain in passes:
        visits = planner.visits[tuple(graph.exp)]
        for layer in chain["paths"]:
            visits.update(graph.points[i] for i in layer)
        planner.branch_anchors.update(chain["anchors"])


def execution_choice(planner, graph, index, scores, best):
    """仅在真实停滞、缺少正信号且预估风险和价值损失有界时打破贪心。"""
    cfg = planner.c
    if (
        planner.stalls < cfg.stall_steps
        or planner.branch_anchors
        or scores[best] > 0
        or graph.bonus is None
    ):
        return best
    candidates = []
    for j, row in enumerate(graph.rows[index]):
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
            counts[planner.project_point(point, child.exp, parent.exp)] += count
        result.append(counts)
    return result


def unassigned_mass(graph, index, row):
    """普通后继按坐标查持久表。显式零值、锚点和已停止的质量不计入。"""
    total = 0.0
    for (label, _), mass in row.prob.items():
        kind, dst = graph.resolve(index, label)
        if kind == "known":
            if not graph.dead(dst) and not graph.assigned(dst):
                total += mass
        elif kind == "unknown" and dst not in graph.store:
            total += mass
    return total


def verify_execution(planner, graph, index, scores, chosen):
    """原选择有未知后继时按原顺序优先、再按 Q 降序，寻找短期可行见证。
    不改链、访问计数或价值。第二步只枚举代表动作，无见证不等于无连续解。
    """
    rows = graph.rows[index]
    unknown = unassigned_mass(graph, index, rows[chosen])
    log = dict(original=rows[chosen].action, unknown=unknown, checks=[], calls=0)
    if not planner.c.verify_unknown or not unknown:
        return chosen, log

    sim = planner.boundary
    remaining = sim.env.limit - sim.env.steps
    start = sim.env.calls
    ranking = sorted(range(len(rows)), key=lambda j: (j != chosen, -scores[j]))
    fallback = None
    for j in ranking:
        target = sim.transition(planner.plan_root, rows[j].action)
        event = sim.event(target)
        if event < 0:
            log["checks"].append([j, "fail_now"])
            continue
        if fallback is None:
            fallback = j
        if event > 0 or remaining == 1:
            log["checks"].append([j, "terminal_ok"])
            break
        if any(sim.event(sim.transition(target, a)) >= 0 for a in planner.actions):
            log["checks"].append([j, "witness"])
            break
        log["checks"].append([j, "no_witness"])
    else:
        j = chosen if fallback is None else fallback
        planner.metrics["verification_fallbacks"] += 1

    log["calls"] = sim.env.calls - start
    planner.metrics["verified_decisions"] += 1
    planner.metrics["verification_calls"] += log["calls"]
    planner.metrics["changed_decisions"] += int(j != chosen)
    return j, log
