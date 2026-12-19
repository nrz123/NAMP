"""最细层的源样本、离散转移、连续控制拟合和按需建图。"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize

from . import sampling
from .coordinates import shift
from .graph import (
    DEAD,
    GOAL,
    Model,
    Row,
    action_key,
    discounted_coefficients,
    effective_law,
    event_of,
)

if TYPE_CHECKING:
    from .planner import Planner


def basis(a):
    a = np.asarray(a)
    # 一维动作 u 对应 [1, u, u²]。多维时还要加入各维之间的交叉项。
    return np.r_[1, a, [a[i] * a[j] for i in range(len(a)) for j in range(i, len(a))]]


def _make_row(planner, k, action, fitted):
    # k 是一个连续状态的编号，source 是它所属的细格点。一个 Row 描述该点的一个动作。
    source = planner.boundary.point(k)
    samples, labels, pooled, holdout = sampling.estimate(
        planner, k, action, source, fitted=fitted
    )
    front = defaultdict(Counter)
    anchors = set()
    effect = 0.0
    weight = 1 / len(samples)
    impacts = sampling.impacts(planner, k, action, samples)
    for target, label, impact in zip(samples, labels, impacts):
        effect += impact * weight
        event = event_of(label[0])
        # 正锚点按格点编号去重，用于调节探索。正、负锚点的价值贡献都保留在概率行中。
        if event == GOAL:
            point = planner.boundary.point(target)
            anchors.add(planner.anchor_ids.setdefault(point, len(planner.anchor_ids)))
        elif event is None:
            # 保存这条边实际到达过的样本编号及其概率份额，供后续补点时追溯。
            front[label][target] += weight
    # raw 保存剪枝前的规律供投影。prob 用于向前扩散，coefficient 用于折扣回传。
    law = effective_law(pooled, planner.c.prune)
    dead = (DEAD, 1) in law
    return Row(
        action=action,
        prob=law,
        coefficient=discounted_coefficients(law, planner.layer_decay),
        cost=0.0 if dead else planner.c.effect * (1 - planner.gamma) * effect,
        front={} if dead else dict(front),
        anchors=anchors,
        validation=effective_law(holdout, planner.c.prune),
        raw=pooled,
        raw_validation=holdout,
    )


def _cached_row(planner, k, action, fitted=False):
    # 细层行建好后只读。粗层基于 law_view 的副本创建自己的行。
    key = (planner.boundary.point(k), action, fitted)
    if key not in planner.row_cache:
        planner.row_cache[key] = _make_row(planner, k, action, fitted)
    return planner.row_cache[key]


def model(planner, active, fit_groups=None):
    # active 以真实根开头，同一格点只保留一组局部转移。
    buckets = defaultdict(list)
    for k in dict.fromkeys(active):
        buckets[planner.boundary.point(k)].append(k)
    groups = list(buckets.values())
    points = list(buckets)
    # rows[i][j] 对应格点 points[i] 的第 j 个动作。先计算代表动作，再尝试补充拟合动作。
    rows = [[_cached_row(planner, group[0], a) for a in planner.actions] for group in groups]

    def assemble():
        return planner.attach_values(Model(groups, rows, planner.fine_exp, points))

    graph = assemble()
    if not planner.c.fit:
        return graph
    scores = graph.scores()
    changed = False
    for i, group in enumerate(groups):
        if len(rows[i]) < 2 or (fit_groups is not None and points[i] not in fit_groups):
            continue
        values = scores[i, : len(rows[i])]
        # 代表动作及顺序在一次决策内固定，同一组 Q 只求解一次。
        key = values.tobytes()
        if key not in planner.fit_cache:
            planner.fit_cache[key] = _fit_control(rows[i], values)
        control = planner.fit_cache[key]
        if any(control == row.action for row in rows[i]):
            continue
        # 只有新动作才需要追加一行。它的 Q 要从采样转移算出，拟合峰值只用于提议动作。
        rows[i].append(_cached_row(planner, group[0], control, True))
        planner.metrics["continuous_proposals"] += 1
        changed = True
    return assemble() if changed else graph


def _fit_control(choices, values):
    """只提出候选。拟合峰值仍要经过与代表动作相同的采样。"""
    initial_action = choices[int(values.argmax())].action
    features = np.stack([basis(row.action) for row in choices])
    # 解带小量正则化的最小二乘，降低样本不足或特征相关导致的数值不稳定。
    ridge = 1e-3 * np.eye(features.shape[1])
    coefficients = np.linalg.solve(features.T @ features + ridge, features.T @ values)
    # 从 Q 最高的代表动作出发，在各维 [−1, 1] 内最小化拟合值的相反数，得到局部候选。
    optimum = minimize(
        lambda control: -float(basis(control) @ coefficients),
        initial_action,
        bounds=[(-1, 1)] * len(initial_action),
        method="L-BFGS-B",
        options={"maxiter": 16},
    )
    return action_key(np.clip(optimum.x, -1, 1))


def build(planner: Planner, root):
    """按首达质量补点，每个细格点至多保留 point_witnesses 个源样本。"""
    # 细图从真实根开始，先用约八成预算，剩余空间供粗层引导补点。
    active = [root]
    planner.point_budget = planner.c.budget
    initial_budget = max(2, int(0.8 * planner.point_budget))
    root_point = planner.boundary.point(root)
    # mass 的键是本层要展开的格点，值是到达它的概率质量。根点从 1 开始。
    mass = {root_point: 1.0}
    expanded = 0
    stopped = 0.0
    omitted = 0.0
    for _ in range(planner.c.depth):
        if not mass:
            break
        graph = model(planner, active, fit_groups=mass)
        selected = graph.plan_select()
        arrivals = Counter()
        witnesses = defaultdict(Counter)
        for point, weight in mass.items():
            expanded += 1
            i = graph.point_ix[point]
            row = graph.rows[i][selected[i]]
            for (key, t), probability in row.prob.items():
                if event_of(key) is not None:
                    continue
                target = shift(point, key[1])
                if target in graph.point_ix:
                    stopped += weight * probability
                    continue
                # 比如到达源点的概率为 0.4，转向目标的条件概率为 0.5，这条边贡献 0.2。
                # 同层其他来源还能继续累加到这个目标。
                arrivals[target] += weight * probability
                for handle, share in row.front.get((key, t), {}).items():
                    witnesses[target][handle] += weight * share
        next_mass = {}
        point_count = len(graph.points)
        ranked = sorted(arrivals, key=lambda handle: -arrivals[handle])
        # 只计算有来源、未入图、因预算而可能丢弃的到达质量。
        masses = [arrivals[x] for x in ranked if witnesses[x]]
        while planner.point_budget < planner.c.budget_cap:
            free = max(0, initial_budget - point_count)
            if sum(masses[free:]) <= planner.c.omitted_limit:
                break
            planner.point_budget = min(2 * planner.point_budget, planner.c.budget_cap)
            initial_budget = max(2, int(0.8 * planner.point_budget))
            planner.metrics["budget_increases"] += 1
        planner.metrics["peak_budget"] = max(
            planner.metrics["peak_budget"], planner.point_budget
        )
        # 按到达质量从大到小添加格点。保留的连续样本让新格点后续可以继续调用动力学。
        for target in ranked:
            if point_count >= initial_budget or not witnesses[target]:
                omitted += arrivals[target]
                continue
            active.extend(h for h, _ in witnesses[target].most_common(planner.c.point_witnesses))
            point_count += 1
            if arrivals[target] > 0:
                next_mass[target] = arrivals[target]
        mass = next_mass
    planner.metrics["fine_build_unique_expanded"] += expanded
    planner.metrics["fine_build_repeat_mass"] += stopped
    planner.metrics["fine_build_budget_omitted_mass"] += omitted
    return active, model(planner, active)
