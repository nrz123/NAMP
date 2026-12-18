"""最细层的源样本、离散转移、连续控制拟合和按需建图。"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize

from . import sampling
from .graph import (
    DEAD,
    GOAL,
    Model,
    Row,
    action_key,
    discounted_coefficients,
    event_of,
)

if TYPE_CHECKING:
    from .planner import Planner


def basis(a):
    a = np.asarray(a)
    return np.r_[1, a, [a[i] * a[j] for i in range(len(a)) for j in range(i, len(a))]]


def rawrow(planner, k, action):
    key = planner.row_key(k, action)
    if key not in planner.raw:
        planner.raw[key] = [
            sampling.suffix(planner, k, action, group[: planner.c.samples])
            for group in sampling.bank(planner, k)
        ]
    return planner.raw[key]


def _make_row(planner, k, action, fitted):
    exp = planner._fine_exp
    source = planner.point(k, exp)
    samples, labels, pooled, holdout = sampling.estimate(
        planner, k, action, source, exp, fitted=fitted
    )
    front = defaultdict(Counter)
    anchors = set()
    effect = 0.0
    weight = 1 / len(samples)
    for (target, _, impact), label in zip(samples, labels):
        effect += impact * weight
        event = event_of(label[0])
        if event == GOAL:
            anchors.add(planner.anchor_id(planner.point(target, exp)))
        elif event is None:
            front[label][target] += weight
    law = planner.effective_law(pooled)
    dead = (DEAD, 1) in law
    return Row(
        action=action,
        prob=law,
        coefficient=discounted_coefficients(law, planner.layer_decay),
        cost=0.0 if dead else planner.c.effect * (1 - planner.gamma) * effect,
        front={} if dead else dict(front),
        anchors=anchors,
        validation=planner.effective_law(holdout),
        raw=pooled,
        raw_validation=holdout,
    )


def _cached_row(planner, k, action, fitted=False):
    # 同一次决策内固定采样前缀。每次组图复制行，避免共享可变字段。
    key = (planner.row_key(k, action), fitted)
    if key not in planner.row_cache:
        planner.row_cache[key] = _make_row(planner, k, action, fitted)
    return replace(planner.row_cache[key])


def model(planner, active, exp, fit_groups=None):
    groups = planner.partition(active, exp)
    points = [planner.point(group[0], exp) for group in groups]
    rows = [[_cached_row(planner, group[0], a) for a in planner.actions] for group in groups]

    def assemble():
        return planner.attach_values(Model(groups, rows, exp, points))

    graph = assemble()
    if not planner.c.fit:
        return graph
    scores = graph.scores()
    changed = False
    for i, group in enumerate(groups):
        if len(rows[i]) < 2 or (fit_groups is not None and points[i] not in fit_groups):
            continue
        control = _fit_control(rows[i], scores[i, : len(rows[i])])
        if any(control == row.action for row in rows[i]):
            continue
        rows[i].append(_cached_row(planner, group[0], control, True))
        planner.metrics["continuous_proposals"] += 1
        changed = True
    return assemble() if changed else graph


def _fit_control(choices, values):
    """只提出候选。拟合峰值仍要经过与代表动作相同的采样。"""
    initial_action = choices[int(values.argmax())].action
    features = np.stack([basis(row.action) for row in choices])
    ridge = 1e-3 * np.eye(features.shape[1])
    coefficients = np.linalg.solve(features.T @ features + ridge, features.T @ values)
    optimum = minimize(
        lambda control: -float(basis(control) @ coefficients),
        initial_action,
        bounds=[(-1, 1)] * len(initial_action),
        method="L-BFGS-B",
        options={"maxiter": 16},
    )
    return action_key(np.clip(optimum.x, -1, 1))


def build(planner: Planner, root):
    """One first-arrival traversal on fine vertex identities.
    Own at most point_witnesses measured physical states per revealed point.
    """
    active = [root]
    exp = np.zeros(planner.d, int)
    planner.point_budget = planner.c.budget
    initial_budget = max(2, int(0.8 * planner.point_budget))
    root_point = planner.point(root, exp)
    mass = {root_point: 1.0}
    seen = {root_point}
    expanded = set()
    stopped = 0.0
    omitted = 0.0
    for _ in range(planner.c.depth):
        if not mass:
            break
        graph = model(planner, active, exp, fit_groups=set(mass))
        scores = graph.scores()
        selected = graph.plan_select(scores)
        arrivals = Counter()
        witnesses = defaultdict(Counter)
        for point, weight in mass.items():
            assert point not in expanded
            expanded.add(point)
            i = graph.point_ix[point]
            row = graph.rows[i][selected[i]]
            for (key, t), probability in row.prob.items():
                lab = graph.resolve(i, key)
                if lab[0] == "known":
                    target = graph.points[lab[1]]
                    if target in seen:
                        stopped += weight * probability
                    else:
                        arrivals[target] += weight * probability
                elif lab[0] == "unknown":
                    target = lab[1]
                    if target in seen:
                        stopped += weight * probability
                    else:
                        arrivals[target] += weight * probability
                        for handle, share in row.front.get((key, t), {}).items():
                            witnesses[target][handle] += weight * share
        allowed = []
        point_count = len(graph.points)
        ranked = sorted(arrivals, key=lambda handle: -arrivals[handle])
        # 只计算有来源、未入图、因预算而可能丢弃的到达质量。
        masses = [arrivals[x] for x in ranked if x not in graph.point_ix and witnesses[x]]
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
        for target in ranked:
            if target not in graph.point_ix:
                if point_count >= initial_budget or not witnesses[target]:
                    omitted += arrivals[target]
                    continue
                active.extend(
                    handle
                    for handle, _ in witnesses[target].most_common(planner.c.point_witnesses)
                )
                point_count += 1
            allowed.append(target)
        seen.update(allowed)
        mass = {handle: arrivals[handle] for handle in allowed if arrivals[handle] > 0}
    planner.metrics["fine_build_unique_expanded"] += len(expanded)
    planner.metrics["fine_build_repeat_mass"] += stopped
    planner.metrics["fine_build_budget_omitted_mass"] += omitted
    return active, model(planner, active, exp)
