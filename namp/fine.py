"""最细层的源样本、离散转移、连续控制拟合和按需建图。"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize

from . import policy, sampling
from .diffusion import ForwardChain, diffuse
from .dynamics import graph_node
from .graph import (
    DEAD,
    GOAL,
    REPEAT,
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
    if hasattr(planner.c, "cross_weight"):
        samples, labels, pooled, holdout, check, check_labels = sampling.estimate(
            planner, k, action, source, fitted=fitted, with_validation=True
        )
    else:
        samples, labels, pooled, holdout = sampling.estimate(
            planner, k, action, source, fitted=fitted
        )
        check = check_labels = ()
    front = defaultdict(Counter)
    anchors = set()
    rewards = Counter()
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
            # 同一格点内有居中和贴边样本。先按连续位置评分，再按实际样本份额合并。
            reward = planner.boundary.waypoint_reward(target)
            if reward:
                rewards[label] += weight * planner.layer_decay ** label[1] * reward
    # raw 保存剪枝前的规律供投影。prob 用于向前扩散，coefficient 用于折扣回传。
    law = effective_law(pooled, planner.c.prune)
    dead = (DEAD, 1) in law
    # 第二组沿用同一格长和动作，单独记录奖励。复用已试算的目标，不再次调用动力学。
    validation_rewards = Counter()
    for target, edge in zip(check, check_labels, strict=True):
        if event_of(edge[0]) is None:
            validation_rewards[edge] += (
                planner.layer_decay * planner.boundary.waypoint_reward(target) / len(check)
            )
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
        rewards=dict(rewards),
        samples=len(samples),
        validation_rewards=dict(validation_rewards),
    )


def _cached_row(planner, k, action, fitted=False):
    if getattr(planner, "engine", None) == "direct":
        return planner.increment.row(planner, k, action)
    # 细层行建好后只读。粗层基于 law_view 的副本创建自己的行。
    key = (planner.boundary.point(k), action, fitted)
    if key not in planner.row_cache:
        planner.row_cache[key] = _make_row(planner, k, action, fitted)
    return planner.row_cache[key]


def model(planner, active, fit_groups=None):
    """active 以真实根开头。fit_groups 给出待拟合的图内编号，省略时拟合所有格点。"""
    buckets = defaultdict(list)
    for k in dict.fromkeys(active):
        buckets[graph_node(planner.boundary, k)].append(k)
    groups = list(buckets.values())
    points = list(buckets)
    # rows[i][j] 对应格点 points[i] 的第 j 个动作。先计算代表动作，再尝试补充拟合动作。
    if getattr(planner, "engine", None) == "direct":
        rows = [planner.increment.representatives(planner, group[0]) for group in groups]
    elif getattr(planner, "engine", "reference") != "reference":
        from .matrix import representative_rows

        rows = [representative_rows(planner, group[0], _cached_row) for group in groups]
    else:
        rows = [
            [_cached_row(planner, group[0], a) for a in planner.actions] for group in groups
        ]

    # 固定上轮提出的连续动作，避免补算时重新拟合又换成另一个未覆盖的动作。
    target = getattr(planner, "root_target", None)
    fixed_fit = target is not None and target not in planner.actions
    if fixed_fit:
        rows[0].append(_cached_row(planner, groups[0][0], target, True))

    def assemble():
        updates = getattr(planner, "increment", None)
        graph = (
            Model(groups, rows, planner.fine_exp, points)
            if updates is None
            else updates.model(planner, groups, rows, planner.fine_exp, points)
        )
        planner.attach_values(graph)
        # 同一轮可能先增长、再补点重建，所有细图都要使用同一个根动作。
        if target is not None:
            graph.root_choice = next(j for j, r in enumerate(rows[0]) if r.action == target)
        return graph

    fast_root = (
        getattr(planner, "engine", None) in ("fast", "cached", "batch", "mapped", "direct")
        and getattr(planner, "fit_root_only", False)
        and planner.c.fit
        and not fixed_fit
    )
    # Within one pass a patch can change the known/external partition but
    # never the regional values. Keep the proposed root control until backup.
    if fast_root and planner.increment.root_fit is not None:
        proposal = planner.increment.root_fit
        if proposal not in planner.actions:
            rows[0].append(_cached_row(planner, groups[0][0], proposal, True))
        return assemble()
    graph = assemble()
    if not planner.c.fit:
        return graph
    # In root-only comparisons keep all representative rows everywhere.
    # A growing frontier not containing the physical root needs no fit.
    root_only = getattr(planner, "fit_root_only", False)
    if root_only and (fixed_fit or (fit_groups is not None and 0 not in fit_groups)):
        return graph
    scores = graph.scores(0)[None, :] if root_only else graph.scores()
    changed = False
    for i, group in enumerate(groups[:1] if root_only else groups):
        if len(rows[i]) < 2 or (fit_groups is not None and i not in fit_groups):
            continue
        if i == 0 and fixed_fit:
            continue
        values = scores[i, : len(rows[i])]
        # 代表动作及顺序在一次决策内固定，同一组 Q 只求解一次。
        key = values.tobytes()
        if key not in planner.fit_cache:
            if getattr(planner, "engine", None) == "fast":
                from .matrix import projected_control

                planner.fit_cache[key] = projected_control(rows[i], values)
            else:
                planner.fit_cache[key] = _fit_control(rows[i], values)
        control = planner.fit_cache[key]
        if fast_root:
            planner.increment.root_fit = control
        if any(control == row.action for row in rows[i]):
            continue
        # 只有新动作才需要追加一行。它的 Q 要从实际转移规律算出，拟合峰值只用于提议动作。
        rows[i].append(_cached_row(planner, group[0], control, True))
        planner.metrics["continuous_proposals"] += 1
        changed = True
    return assemble() if changed else graph


def _fit_control(choices, values):
    """只提出候选。拟合峰值仍要经过与代表动作相同的动力学评估。"""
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


def _admit(planner, active, graph, edges):
    """按首达概率添加格点。先用约八成预算，剩下的留给粗层引导补点。"""
    # 按上一层的入图顺序累计候选。概率相等时，优先采用先入图的来源。
    # 正式链保留原转移次序，保证价值回传顺序不受补点排序影响。
    if hasattr(edges, "admissions"):
        arrivals, witnesses = edges.admissions()
    else:
        arrivals, witnesses = _candidates(edges)
    return _rank(planner, active, graph, arrivals, witnesses)


def _candidates(edges):
    arrivals = Counter()
    witnesses = defaultdict(Counter)
    for _, (kind, point), weight, contribution, sources in sorted(edges, key=lambda e: e[0]):
        if kind != "unknown":
            continue
        arrivals[point] += contribution
        for handle, share in sources.items():
            witnesses[point][handle] += weight * share
    return arrivals, witnesses


def _rank(planner, active, graph, arrivals, witnesses):
    cfg = planner.c
    ranked = arrivals.most_common()
    masses = [weight for point, weight in ranked if witnesses[point]]
    # Direct planning uses the full grid allowance during normal forward expansion.
    share = 1.0 if getattr(planner, "engine", None) == "direct" else 0.8
    limit = max(2, int(share * planner.point_budget))
    while planner.point_budget < cfg.budget_cap:
        if sum(masses[max(0, limit - graph.n) :]) <= cfg.omitted_limit:
            break
        planner.point_budget = min(2 * planner.point_budget, cfg.budget_cap)
        limit = max(2, int(share * planner.point_budget))
        planner.metrics["budget_increases"] += 1
    planner.metrics["peak_budget"] = max(planner.metrics["peak_budget"], planner.point_budget)

    # 补算根动作时，若一层装不下，先收未赋值后继。同类仍按首达概率排序。
    # 上轮已赋值的点即使暂时在图外，评估 Q 时仍可按坐标读回。
    if graph.n == 1 and graph.root_choice is not None and len(ranked) > limit - 1:
        ranked.sort(key=lambda item: policy.covered(graph.store, item[0]))
    added = {}
    for point, weight in ranked:
        if graph.n + len(added) >= limit or not witnesses[point]:
            planner.metrics["fine_build_budget_omitted_mass"] += weight
            continue
        # model 按 active 的首次出现顺序编号。只有相同节点键的样本才会合并。
        added[point] = graph.n + len(added)
        active.extend(k for k, _ in witnesses[point].most_common(cfg.point_witnesses))
    return added


def build(planner: Planner, root):
    """从根出发，逐层建立细图并保存概率链。返回源样本、最终细图和可直接使用的链。"""
    if hasattr(planner, "increment"):
        planner.increment.begin()
    active = [root]
    planner.point_budget = planner.c.budget
    chain = ForwardChain(0)  # active 的第一个状态是根，后续只向末尾追加
    expanded_rows = {}

    def admit(graph, edges):
        if hasattr(getattr(planner, "increment", None), "admit_fine"):
            return planner.increment.admit_fine(planner, active, graph, chain, edges)
        return _admit(planner, active, graph, edges)

    for _ in range(planner.c.depth):
        if not chain.mass:
            break
        # 只对本层的格点拟合动作。编号对应 active 按格点去重后的顺序。
        graph = model(planner, active, fit_groups=chain.mass)
        selected = graph.plan_select()
        for i in chain.mass:
            expanded_rows[i] = graph.forward_row(i, selected[i])
        if hasattr(graph, "capture"):
            graph.capture(chain)
        chain.advance(graph, selected, admit)

    planner.metrics["fine_build_unique_expanded"] += len(expanded_rows)
    planner.metrics["fine_build_repeat_mass"] += chain.events[REPEAT]
    # 补齐最后一层和其余格点的拟合动作。动作编号相同也可能对应不同拟合值，
    # 因此直接核对缓存中的 Row 对象。未展开的末层行为不影响前向传播。
    complete = not planner.c.fit or (
        getattr(planner, "engine", None) in ("fast", "cached", "batch", "mapped", "direct")
        and getattr(planner, "fit_root_only", False)
    )
    if (
        getattr(planner, "engine", "reference") == "reference"
        or not complete
        or len(active) != sum(map(len, graph.groups))
    ):
        graph = model(planner, active)
    selected = graph.plan_select()
    changed = any(
        graph.forward_row(i, selected[i]) is not row for i, row in expanded_rows.items()
    )
    # 若先前预算外的点后来入图，它的首次到达深度可能提前，必须按最终图再算。
    if changed or not chain.seen_unknown.isdisjoint(graph.point_ix):
        planner.metrics["fine_chain_rebuilds"] += 1
        if hasattr(graph, "snapshots"):
            graph.snapshots.clear()
        result = diffuse(planner, graph)
    else:
        planner.metrics["fine_chain_reuses"] += 1
        if hasattr(graph, "remember"):
            graph.remember(chain, selected)
        result = chain.save(planner, graph, selected)
    return active, graph, result
