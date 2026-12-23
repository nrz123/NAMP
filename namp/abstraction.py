"""相邻尺度抽象。直接来源分行保留，只有无直接来源的点允许同层插值。"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from .coordinates import exponent, neighbor_weights, project, shift
from .diffusion import diffuse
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
    effective_law,
    event_of,
    move,
)
from .inheritance import next_offset
from .models import tv

if TYPE_CHECKING:
    from .planner import Planner


def _mix(laws, weights):
    """邻居的增量可复用，邻居的终止事件不能在新位置充当锚点。"""
    pooled = Counter()
    for weight, law in zip(weights, laws):
        for (label, duration), probability in law.items():
            if event_of(label) in (GOAL, FAIL):
                # 邻点触及终止区不能证明从这里也会触及。保留能借用的位移，去掉确定的成败判断。
                label = ("delta", label[1], UNKNOWN) if label[0] == "delta" else UNKNOWN
            pooled[label, duration] += weight * probability
    return dict(pooled)


def _abstract_row(planner, probabilities, holdout, action, *, inferred):
    # 先投影或融合，再剪枝；剪掉的概率不会补入其他目标。
    law = effective_law(probabilities, planner.c.prune)
    validation = effective_law(holdout, planner.c.prune)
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
            # 例如投影后 0.6 留在原地、0.4 向右。停止质量记 0.6，向右仍只有 0.4。
            label = DEAD
        out[label, duration] += weight
    return dict(out)


class Projection:
    """只持有离散数据；每个点使用自己的起点相位计算粗增量。"""

    def __init__(self, lower: LawView, scale, grid=None):
        self.lower = lower
        self.scale = scale
        self.grid = grid
        self.known = set(lower.points)
        self.mapped = [self.map_point(point) for point in lower.points]
        # buckets[粗坐标] 收集映射到这里的所有下层点编号，每个来源都可贡献一条抽象行为。
        self.buckets = defaultdict(list)
        for index, point in enumerate(self.mapped):
            self.buckets[point].append(index)

    def map_point(self, point):
        out = project(point, self.lower.exp, self.scale)
        if self.grid is None:
            return out
        return tuple(
            self.grid.project(
                np.array([point], object), np.array([out], object), self.lower.exp, self.scale
            )[0].tolist()
        )

    def label(self, index, label):
        if label[0] != "delta":
            return label
        # 先求下层终点，再投影两端并相减。只把位移除以格长倍数会丢掉起点的位置。
        # 例如格长翻倍时，0→1 映成 0→1，1→2 却映成 1→1，后者成为自循环。
        target = shift(self.lower.points[index], label[1])
        mapped_target = self.map_point(target)
        return move(self.mapped[index], mapped_target, event_of(label))

    def law(self, index, distribution):
        out = Counter()
        for (label, t), weight in distribution.items():
            out[self.label(index, label), t] += weight
        if not math.isclose(sum(out.values()), 1, abs_tol=1e-10, rel_tol=1e-5):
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
                # 保存下层边的编号和质量。粗层若请求补点，就能沿编号逐层找回细层样本。
                front[mapped, t][ChildEdge(index, row.row_id, label, t)] += weight
        return dict(front)


def _direct_rows(planner, projection):
    updates = getattr(planner, "increment", None)
    if updates is not None:
        return [
            updates.bucket(planner, projection, children, _direct_group)
            for children in projection.buckets.values()
        ]
    return [
        _direct_group(planner, projection, children) for children in projection.buckets.values()
    ]


def _direct_group(planner, projection, children, *, remove_stopped=False):
    choices = []
    # 同一粗点的不同下层来源分别建行。上层可在这些规律中选择，无需知道物理控制量。
    for index in children:
        source = projection.lower.rows[index]
        law = projection.law(index, source.prob)
        if remove_stopped and all(label == DEAD for label, _ in law):
            # A geometrically valid child may yield no action at this scale.
            continue
        validation = (
            law
            if remove_stopped and source.validation is source.prob
            else projection.law(index, source.validation)
        )
        row = _abstract_row(
            planner,
            law,
            validation,
            ("abstract", index),
            inferred=source.inferred,
        )
        row.samples = source.samples
        row.front = projection.route(index, row.law)
        # 只投影有直接证据的奖励。零位移已移除，邻居插值也不产生过门证据。
        for (label, duration), reward in source.rewards.items():
            edge = projection.label(index, label), duration
            if edge in row.law:
                row.rewards[edge] = row.rewards.get(edge, 0.0) + reward
        if any(event_of(label) == GOAL for label, _ in row.prob):
            row.anchors = set(source.anchors)
        choices.append(row)
    apply_support(planner.c, choices, ignore_stops=remove_stopped)
    return choices


def _interpolate(planner, graph, target, selected):
    # 普通图和历史邻居子集借出所选行，混合策略图借出加权转移行。
    grid = getattr(getattr(planner, "increment", None), "grid", None)
    cyclic = grid is not None and grid.periodic
    points = grid.neighbors(graph.points, target, graph.exp) if cyclic else graph.points
    donors, weights = neighbor_weights(points, target, planner.c.nearest_g)
    chosen = tuple(int(selected[i]) for i in donors)
    forward = getattr(graph, "forward_row", lambda i, j: graph.rows[i][j])
    rows = [forward(i, j) for i, j in zip(donors, chosen)]
    law = _mix([r.law for r in rows], weights)
    holdout = _mix([r.holdout for r in rows], weights)
    if cyclic:
        law = grid.wrap_law(law, target, graph.exp)
        holdout = grid.wrap_law(holdout, target, graph.exp)
    row = _abstract_row(
        planner,
        law,
        holdout,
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
    updates = getattr(planner, "increment", None)
    if hasattr(updates, "partition_model"):
        return updates.partition_model(planner, lower, tuple(map(int, scale)))
    projection = (
        Projection(lower, scale) if updates is None else updates.projection(lower, scale)
    )
    points = list(projection.buckets)
    groups = list(projection.buckets.values())
    rows = _direct_rows(planner, projection)
    root = points.index(projection.mapped[lower.root])
    direct = len(points)

    def assemble():
        # 新点只改变图索引和可达性，不会改变已投影的概率行。
        create = Model if updates is None else partial(updates.model, planner)
        graph = create(
            groups.copy(),
            rows.copy(),
            scale,
            points.copy(),
            source_exp=lower.exp,
            root_index=root,
        )
        # 保存每个下层点当时选择的行号。回传前会检查粗图和冻结的下层链是否来自相同选择。
        graph.offset = next_offset(lower.offset or (0,) * len(source), source, scale)
        graph.lower_selected_rows = tuple(r.row_id for r in lower.rows)
        return planner.attach_values(graph)

    graph = assemble()
    limit = planner.c.interp_budget
    if getattr(planner, "engine", None) == "direct" and not getattr(
        planner, "direct_interpolation", False
    ):
        limit = 0
    if not planner.c.independent_interp:
        limit = min(limit, planner.point_budget - direct)
    for _ in range(limit):
        chain = diffuse(planner, graph)
        unknown = Counter(
            {label[1]: w for label, w in chain["events"].items() if label[0] == "unknown"}
        )
        if not unknown:
            break
        # 先补到达质量最大的图外点。图变化后重新扩散，因为可达的后续格点也可能变化。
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


def apply_support(cfg, choices, *, ignore_stops=False):
    """每个直接子点只贡献一条规律。推测行不能成为支持证据。"""
    laws = [row.law for row in choices]
    if ignore_stops:
        # Stop mass is accounting only. Compare remaining probabilities as-is.
        laws = [{edge: p for edge, p in law.items() if edge[0] != DEAD} for law in laws]
    direct = [law for row, law in zip(choices, laws) if not row.inferred and law]
    for row, law in zip(choices, laws):
        row.support = (
            (sum(similarity(law, other, cfg.law_tau) for other in direct) / len(direct))
            if direct
            else 0.0
        )
        # 与直接来源越相近，额外成本越低。它影响行为评分，不决定是否继续粗化。
        row.cost += cfg.support_penalty * (1 - row.support)
        if all(label == DEAD for label, _ in row.law):
            row.cost = 0.0
