"""相邻尺度抽象。直接来源分行保留，只有无直接来源的点允许同层插值。"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import TYPE_CHECKING

import numpy as np

from .coordinates import exponent, neighbor_weights, shift
from .graph import (
    DEAD,
    FAIL,
    GOAL,
    UNKNOWN,
    ChildEdge,
    LawView,
    Model,
    Row,
    discounted_coefficients,
    event_of,
    move,
)
from .models import tv

if TYPE_CHECKING:
    from .planner import Planner


def _mix(laws, weights):
    """邻居的增量可复用，邻居的终止事件不能在新位置充当锚点。"""
    pooled = Counter()
    for weight, law in zip(weights, laws):
        for (label, duration), probability in law.items():
            if event_of(label) in (GOAL, FAIL):
                label = ("delta", label[1], UNKNOWN) if label[0] == "delta" else UNKNOWN
            pooled[label, duration] += weight * probability
    return dict(pooled)


def _abstract_row(planner, probabilities, holdout, action, *, inferred):
    # 先投影或融合，再剪枝；剪掉的概率不会补入其他目标。
    law = planner.effective_law(probabilities)
    validation = planner.effective_law(holdout)
    effect = sum(
        probability * float(np.mean(np.abs(label[1]) >= planner.c.effect_threshold))
        for (label, _), probability in law.items()
        if label[0] == "delta" and event_of(label) is None
    )
    return Row(
        action=action,
        prob=law,
        coefficient=discounted_coefficients(law, planner.layer_decay),
        cost=planner.c.effect * (1 - planner.gamma) * effect,
        front={},
        anchors=set(),
        validation=validation,
        inferred=inferred,
        raw=probabilities,
        raw_validation=holdout,
    )


def drop_self_loops(projected):
    """普通零位移只作为停止质量记账。DEAD 没有空间坐标、后继值或可扩散质量。"""
    out = Counter()
    for (label, duration), weight in projected.items():
        if label[0] == "delta" and event_of(label) is None and not any(label[1]):
            label = DEAD
        out[label, duration] += weight
    return dict(out)


class Projection:
    """只持有离散数据；每个点使用自己的起点相位计算粗增量。"""

    def __init__(self, lower: LawView, scale, project_point):
        self.lower = lower
        self.scale = scale
        self.project_point = project_point
        self.indices = {point: i for i, point in enumerate(lower.points)}
        self.known = self.indices.keys()
        self.mapped = [project_point(point, lower.exp, scale) for point in lower.points]
        self.buckets = defaultdict(list)
        for index, point in enumerate(self.mapped):
            self.buckets[point].append(index)

    def label(self, index, label):
        if label[0] != "delta":
            return label
        target = shift(self.lower.points[index], label[1])
        mapped_target = self.project_point(target, self.lower.exp, self.scale)
        return move(self.mapped[index], mapped_target, event_of(label))

    def law(self, index, distribution):
        out = Counter()
        for (label, t), weight in distribution.items():
            out[self.label(index, label), t] += weight
        if not np.isclose(sum(out.values()), 1, atol=1e-10):
            raise AssertionError("projection mass")
        return drop_self_loops(out)

    def route(self, index, law):
        """只有缺少直接来源的非终止目标才需要向下层请求证据。"""
        front = defaultdict(Counter)
        row = self.lower.rows[index]

        for (label, t), weight in row.prob.items():
            if label[0] != "delta" or event_of(label) is not None:
                continue
            if shift(self.lower.points[index], label[1]) in self.known:
                continue
            mapped = self.label(index, label)
            point = shift(self.mapped[index], mapped[1])
            if (mapped, t) in law and point not in self.buckets:
                front[mapped, t][ChildEdge(index, row.row_id, label, t)] += weight
        return dict(front)


def _direct_rows(planner, projection):
    rows = []
    for children in projection.buckets.values():
        choices = []
        for index in children:
            source = projection.lower.rows[index]
            row = _abstract_row(
                planner,
                projection.law(index, source.prob),
                projection.law(index, source.validation),
                ("abstract", index),
                inferred=source.inferred,
            )
            row.front = projection.route(index, row.law)
            if any(event_of(label) == GOAL for label, _ in row.prob):
                row.anchors = set(source.anchors)
            choices.append(row)
        apply_support(planner.c, choices)
        rows.append(choices)
    return rows


def _interpolate(planner, graph, target, selected):
    donors, weights = neighbor_weights(graph.points, target, planner.c.nearest_g)
    chosen = tuple(int(selected[i]) for i in donors)
    rows = [graph.rows[i][j] for i, j in zip(donors, chosen)]
    row = _abstract_row(
        planner,
        _mix([r.law for r in rows], weights),
        _mix([r.holdout for r in rows], weights),
        ("interpolated", graph.n),
        inferred=True,
    )
    return row


def abstract_model(planner: Planner, lower: LawView, exp) -> Model:
    if not isinstance(lower, LawView):
        raise TypeError("expected sanitized LawView")
    scale = np.array(exponent(exp, planner.d))
    source = np.array(exponent(lower.exp, planner.d))
    if np.any(scale < source) or np.array_equal(scale, source):
        raise ValueError("strict coarsening required")
    planner.metrics["law_abstraction_attempts"] += 1
    projection = Projection(lower, scale, planner.project_point)
    points = list(projection.buckets)
    groups = list(projection.buckets.values())
    rows = _direct_rows(planner, projection)
    root = points.index(projection.mapped[lower.root])
    direct = len(points)

    def assemble():
        # 新点只改变图索引和可达性，不会改变已投影的概率行。
        graph = Model(
            groups.copy(),
            rows.copy(),
            scale,
            points.copy(),
            source_exp=lower.exp,
            root_index=root,
        )
        graph.lower_selected_rows = tuple(r.row_id for r in lower.rows)
        return planner.attach_values(graph)

    graph = assemble()
    limit = min(planner.c.interp_budget, planner.point_budget - direct)
    for _ in range(limit):
        chain = planner.diffusion(graph, graph.scores(), None)
        unknown = Counter(
            {label[1]: w for label, w in chain["events"].items() if label[0] == "unknown"}
        )
        if not unknown:
            break
        target = unknown.most_common(1)[0][0]
        row = _interpolate(planner, graph, target, chain["selected"])
        apply_support(planner.c, [row])
        points.append(target)
        rows.append([row])
        groups.append([])
        graph = assemble()
        planner.metrics["interpolated_points_built"] += 1

    planner.metrics["abstract_models_built"] += 1
    planner.metrics["abstract_rows_built"] += sum(map(len, graph.rows))
    planner.metrics["independent_abstract_actions"] += sum(
        len(group) for group in graph.rows[:direct]
    )
    return graph


def similarity(left, right, tau):
    return math.exp(-tv(left, right) / tau)


def apply_support(cfg, choices):
    """每个直接子点只贡献一条规律。推测行不能成为支持证据。"""
    direct = [row for row in choices if not row.inferred]
    for row in choices:
        row.support = (
            (sum(similarity(row.law, other.law, cfg.law_tau) for other in direct) / len(direct))
            if direct
            else 0.0
        )
        row.cost += cfg.support_penalty * (1 - row.support)
        if all(label == DEAD for label, _ in row.law):
            row.cost = 0.0
