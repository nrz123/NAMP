"""启发式价值不确定度。期望与方差分开保存，风险扣分不作为即时奖励反复累加。"""

from math import sqrt

import numpy as np

from .config import RankingConfig
from .graph import DEAD, FAIL, GOAL, event_of
from .models import tv


def mix(v1, v2, difference, weight):
    """两个来源可能相关。不按独立观测合并样本数，同一估计反复融合不降低方差。"""
    return (1 - weight) * v1 + weight * v2 + weight * (1 - weight) * difference**2


def gain(local, parent, delta, similarity, count, cfg):
    """按相对精度和规律相似度融合。抑制分歧大的父值，尤其是向上的修正。"""
    floor = cfg.unknown_std**2 / 16
    trust = (local + floor) / (local + parent + 2 * floor + delta**2)
    if delta > 0:
        trust *= 0.5
    return similarity * trust / (1 + cfg.evidence_rate * count)


def edge_moments(graph, i, row, lab, h, probability, prior, discount):
    """单条转移的折扣收益与后继方差。已知的全自循环点也可位于推演末层。"""
    event = event_of(lab)
    if event is not None:
        value = discount * (int(event == GOAL) - int(event == FAIL))
        return value, 0.0 if event in (GOAL, FAIL, DEAD) else prior

    kind, dst = graph.resolve(i, lab)
    known = kind == "known"
    k = graph.points[dst] if known else dst
    boundary = graph.stopped_boundary(dst) if known else None
    if boundary is not None:
        base, var = boundary, 0.0
    elif known and graph.dead(dst) and not hasattr(graph, "regions"):
        base, var = 0.0, 0.0
    elif hasattr(graph.store, "moments"):
        base, var = graph.store.moments(k, prior)
    else:
        base, var = graph.store.get(k, 0.0), graph.variance.get(k, prior)
    return discount * base + row.rewards.get((lab, h), 0.0) / probability, var


def variance(graph, i, j, cfg, decay):
    """总方差近似。加权后继方差、格内离散程度及验证组分歧分别计入。"""
    row = graph.rows[i][j]
    if graph.dead(i):
        return 0.0
    prior = cfg.unknown_std**2
    if hasattr(graph, "single_variance"):
        return graph.single_variance(i, row, prior, decay)
    mean = second = propagated = 0.0
    for (lab, h), p in row.prob.items():
        if not p:
            continue
        discount = decay**h
        value, var = edge_moments(graph, i, row, lab, h, p, prior, discount)
        mean += p * value
        second += p * value**2
        propagated += p * discount**2 * var
    # 不把重复建链或粗化当作新增样本。插值只给一份名义支持并追加模型误差。
    n = max(1, row.samples)
    spread = max(0.0, second - mean * mean) / n
    disagreement = tv(row.prob, row.validation)
    missed = max(
        0.0,
        sum(p for (lab, _), p in row.validation.items() if event_of(lab) == FAIL)
        - sum(p for (lab, _), p in row.prob.items() if event_of(lab) == FAIL),
    )
    model = prior * (disagreement**2 + (1 - row.support) ** 2 + int(row.inferred))
    return propagated + spread + model + 0.25 * missed**2


def estimates(graph, i, cfg, decay):
    """只在细层用独立样本重估同一行为。两组都读同一张后继表，缺值使用同一初始估计。"""
    rows = graph.rows[i]
    q = graph.scores(i)[: len(rows)]
    weight = getattr(cfg, "cross_weight", 0.0)
    if (
        not weight
        or graph.source_exp is not None
        or getattr(graph, "deterministic", False)
        or graph.dead(i)
    ):
        return q
    for j, row in enumerate(rows):
        other = -row.cost
        for edge, p in row.validation.items():
            label, h = edge
            event = event_of(label)
            if event is not None:
                v = int(event == GOAL) - int(event == FAIL)
            else:
                kind, k = graph.resolve(i, label)
                v = graph.read(k) if kind == "known" else graph.store.get(k, 0.0)
                other += row.validation_rewards.get(edge, 0.0)
            other += p * decay**h * v
        # R156 对同样本量的两组估计对称处理，允许低估值上调。旧版仍只收缩高估。
        delta = other - q[j]
        q[j] += weight * (delta if isinstance(cfg, RankingConfig) else min(delta, 0.0))
    return q


def backup(graph, i, cfg, decay, local=False):
    """按保守分择行动，保存所选行动的期望与方差。"""
    q = estimates(graph, i, cfg, decay)
    var = [variance(graph, i, j, cfg, decay) for j in range(len(q))]
    indices = range(len(q))
    if getattr(graph, "filter_self_loops", False) and not graph.dead(i):
        indices = [a for a in indices if not graph.rows[i][a].stopped]
    j = max(indices, key=lambda a: q[a] - cfg.risk_weight * sqrt(var[a]))
    row = graph.rows[i][j]
    if local and row.inferred:
        return j
    k = graph.points[i]
    if hasattr(graph, "regions"):
        # Mean, variance and revision must describe the same winning region.
        if hasattr(graph.regions, "backup_action"):
            graph.regions.backup_action(graph, i, row, float(q[j]), var[j], cfg.value_fusion_p)
            return j
        signed = getattr(graph.regions.field, "signed", None)
        if signed is not None:
            signed.update(graph, i, row, float(q[j]), var[j], cfg.value_fusion_p)
        else:
            graph.assign(i, float(q[j]), cfg.value_fusion_p, var[j])
        return j
    p = cfg.value_fusion_p if graph.assigned(i) else 0.0
    old = graph.read(i)
    graph.variance[k] = (
        0.0 if graph.dead(i) else mix(var[j], graph.variance.get(k, 0.0), old - q[j], p)
    )
    graph.assign(i, float(q[j]), p)
    return j


def inherit(planner, graph, i, parent, j, confidence, count):
    """父均值按尺度折扣一次，方差按折扣的平方缩小。父值只作为当前回传的初值。"""
    cfg = planner.c
    k = graph.points[i]
    base = graph.read(i)
    v = graph.variance.get(k, cfg.unknown_std**2)
    target = cfg.scale_decay * parent.read(j)
    pv = cfg.scale_decay**2 * parent.variance[parent.points[j]]
    w = gain(v, pv, target - base, confidence, count, cfg)
    # Model.assign 对未赋值点直接覆盖，此处同样要限制首次注入的幅度。
    graph.store[k] = float(base + w * (target - base))
    graph.variance[k] = mix(v, pv, target - base, w)
    planner.metrics["soft_transfers"] += 1
    planner.metrics["opposite_transfers"] += int(base * target < 0)
    planner.metrics["gain_sum"] += float(w)


def adjust(planner, graph, raw):
    """根动作在未校准的 Q 上扣一次风险。供后续调试的各阶段分数按相同动作顺序排列。"""
    cfg = planner.c
    std = np.array(
        [
            sqrt(variance(graph, graph.root, j, cfg, planner.layer_decay))
            for j in range(len(raw))
        ]
    )
    score = raw - cfg.risk_weight * std
    return score, dict(std=std.tolist(), adjusted=score.tolist())


def guard(planner, graph, scores, log):
    """场景可提供确定性的必要条件。仅为能证明越界的动作设置评分上限。"""
    env = planner.boundary.env
    check = getattr(env, "failure_bounds", None)
    cap = min(planner.c.guard_horizon, env.limit - env.steps)
    if not check or not cap or planner.c.use_b:
        return scores
    actions = [r.action for r in graph.rows[graph.root]]
    times, bounds = check(actions, cap, planner.layer_decay)
    log.update(
        horizon=times.tolist(),
        bounded=np.minimum(log["adjusted"], bounds).tolist(),
        unguarded=scores.tolist(),
    )
    planner.metrics["bound_checks"] += len(scores)
    planner.metrics["bounded_actions"] += int(np.count_nonzero(times))
    out = np.minimum(scores, bounds)
    planner.metrics["bound_changes"] += int(out.argmax() != scores.argmax())
    return out
