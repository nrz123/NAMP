"""精度搜索。规划时用 C 和 PUCT 选方向，窗口结束后在 feedback.compare 中成对结算。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch import Tensor
from torch.nn import functional as F

from .attention import SparseChain, adaptive_input, output_heads
from .puct import PUCT

if TYPE_CHECKING:
    from .planner import Planner


def chain_span(graph, chain):
    """每轴从根到本轮有正首达质量的格点的最大位移，单位为本层格长。"""
    if hasattr(graph, "search_chart"):
        graph, chain = graph.search_chart(chain)
    origin = graph.points[chain["root"]]
    reach = [0] * len(origin)
    grid = graph.regions.field.grid
    periods = (
        {}
        if grid is None
        else {i: max(1, count >> int(graph.exp[i])) for i, count in grid.periodic.items()}
    )
    for j, mass in chain["arrivals"].items():
        if mass <= 0 or j == chain["root"]:
            continue
        for i, (x, y) in enumerate(zip(origin, graph.points[j], strict=True)):
            distance = abs(int(x) - int(y))
            if i in periods:
                period = periods[i]
                distance %= period
                distance = min(distance, period - distance)
            reach[i] = max(reach[i], distance)
    return tuple(reach)


def span_limits(graph, chain, limits):
    """2**增量必须严格小于跨度。当前方向表每次最多增加两级。"""
    span = chain_span(graph, chain)
    extra = np.array([int(n > 2) + int(n > 4) for n in span], dtype=int)
    return np.minimum(limits, graph.exp + extra)


def candidates(planner: Planner, exp, *, limits=None) -> np.ndarray:
    """每行是一个格长指数增量。例如 (0, 1) 只把第二维格长翻倍。"""
    if limits is None:
        limits = getattr(planner, "scale_limits", planner.c.max_exp)
    available = np.flatnonzero(exp < limits)
    if not len(available):
        return np.empty((0, planner.d), dtype=int)

    # 按原顺序列出全部可扩轴、除首轴外的组合、各单轴。再尝试一次跨两级。
    axes = np.eye(planner.d, dtype=int)[available]
    unit = np.vstack((axes.sum(axis=0), axes[1:].sum(axis=0), axes))
    unit = unit[unit.any(axis=1)]
    larger = np.minimum(2 * unit, np.maximum(0, limits - exp))
    rows = np.vstack((unit, larger))
    # 多个方向触及指数上限后可能相同。保留首次出现顺序，旧树的下标才能对上。
    _, first = np.unique(rows, axis=0, return_index=True)
    directions = rows[np.sort(first)]

    history = planner.successful_directions
    if planner.c.paired_feedback or len(history) < 4 or len(directions) <= 5:
        return directions

    # 取最近 8 次正反馈的平均方向。保留最相近的 4 个，并让其余方向轮流获得一个名额。
    center = np.mean(history[-8:], axis=0)
    center /= max(np.linalg.norm(center), 1e-12)
    similarity = [center @ row / np.linalg.norm(row) for row in directions]
    rank = np.argsort(-np.asarray(similarity), kind="stable")
    other = rank[4:]
    explore = other[planner.branch % len(other)]
    planner.metrics["candidate_refinements"] += 1
    return directions[np.append(rank[:4], explore)]


def top_blend(cfg, directions: np.ndarray, scores: Tensor, ranked: Tensor):
    """返回粗化增量和访问分配。只有得分高且方向两两接近的候选才能一起融合。"""
    best = ranked[0]
    vectors = torch.as_tensor(directions, dtype=scores.dtype)
    unit = F.normalize(vectors, dim=1)
    group = []
    for i in ranked.tolist():
        # 已按分数降序排列。分数不够就可以结束，角度不合则只跳过当前方向。
        if scores[i] < cfg.fuse_score or scores[best] - scores[i] > cfg.fuse_gap:
            break
        if not group or torch.all(unit[group] @ unit[i] + 1e-12 >= cfg.fuse_cos):
            group.append(i)
        if len(group) == cfg.fuse_top_k:
            break

    target = torch.zeros_like(scores)
    if len(group) < 2:
        # 通过门槛的方向不足两个时，直接选第一名。
        target[best] = 1
        return directions[best.item()], target

    weights = torch.softmax((scores[group] - scores[best]) / cfg.fuse_temperature, dim=0)
    # 在指数空间加权，再逐维就近取整。半格向上，和格点坐标使用同一平局规则。
    direction = torch.floor(weights @ vectors[group] + 0.5).long()
    matches = (vectors[ranked] == direction).all(dim=1)
    if matches.any():
        # 融合结果刚好等于入围的已有方向时，完整的一次访问都归给该方向。
        target[ranked[matches][0]] = 1
    else:
        target[group] = weights
    return direction.numpy(), target


@dataclass(frozen=True)
class Credit:
    """保存决策时的输入和方向选择，确保稍后回报归到当时的节点和输出槽。"""

    node: PUCT
    features: SparseChain
    heads: Tensor  # 候选下标 → C 的输出槽位，与注意力的头数无关
    target: Tensor  # 和为 1 的访问分配，同时作为 C 的训练目标
    direction: np.ndarray  # 给整数格点投影使用的最终增量
    reference: tuple | None = None  # 对照方向的下标与实际格长增量
    matrix: csr_matrix | None = None  # C 完整输入，包含附加行

    def alternative(self):
        if self.reference is None:
            raise ValueError("no independent alternative")
        i, direction = self.reference
        target = torch.zeros_like(self.target)
        target[i] = 1
        return replace(self, target=target, direction=direction, reference=None)


def choose_direction(planner: Planner, graph, chain) -> Credit | None:
    """根据当前尺度的链选一次粗化方向。没有可扩维度时返回 None。"""
    if hasattr(graph, "search_chart"):
        graph, chain = graph.search_chart(chain)
    updates = getattr(planner, "increment", None)
    reuse = planner.c.paired_feedback and hasattr(updates, "inputs")
    scale = tuple(graph.exp)
    limits = getattr(planner, "scale_limits", planner.c.max_exp)
    slot_key = scale
    if getattr(planner, "limit_by_span", False):
        # 同一精度在下一轮可能采用不同的首动作，不能沿用上一轮的可扩轴。
        bounded = span_limits(graph, chain, limits)
        planner.metrics["span_limited_axes"] += int(
            np.count_nonzero(bounded < np.minimum(limits, graph.exp + 2))
        )
        if not np.any(graph.exp < bounded):
            planner.metrics["span_stops"] += int(np.any(graph.exp < limits))
            return None
        limits = bounded
        slot_key = (scale, tuple(limits))
    if reuse and slot_key in updates.slots:
        directions, heads = updates.slots[slot_key]
    else:
        directions = candidates(planner, graph.exp, limits=limits)
        if not len(directions):
            return None
        heads = output_heads(directions, graph.exp < limits)
        if reuse:
            updates.slots[slot_key] = directions, heads
    if hasattr(updates, "available_directions"):
        keep = updates.available_directions(planner, graph.exp, directions)
        if not any(keep):
            return None
        directions, heads = directions[keep], heads[keep]
    old = None
    if reuse:
        local, features, matrix, key = updates.inputs(planner, graph, chain)
    else:
        local = SparseChain.from_chain(graph, chain, planner.c.c_window)
        features = key = local
        matrix = local.matrix
    if planner.c.paired_feedback:
        if not reuse:
            env = planner.boundary.env
            features, matrix, bins = adaptive_input(
                graph, chain, planner.c, env.search_context(env.s)
            )
            key = replace(local, context=bins)
        old = planner.legacy.get((tuple(graph.exp), local))
        planner.metrics["local_root_only"] += int(len(local.entries) == 1)
        planner.metrics["full_root_only"] += int(len(features.entries) == 1)
        planner.metrics["outside_points"] += len(features.entries) - len(local.entries)

    if getattr(planner.C, "extra_inputs", 0) == 2:
        from .value_input import signed_input

        # The spatial cache and PUCT key remain compatible with old visits.
        # Refresh values after each backup, before looking up the C prior.
        matrix = signed_input(graph, chain, features, matrix)
        planner.metrics["value_input_rows"] += len(features.entries)

    # 新版先建立完整方向表，再按分数入围。轮换或排名变化不会改写下标。
    context = (tuple(graph.exp), key, tuple(map(tuple, directions)))
    if context not in planner.tree:
        planner.tree[context] = PUCT.empty(len(directions))
    node = planner.tree[context]
    if node.restored:
        planner.metrics["restored_puct_context_hits"] += 1
        node.restored = False

    # 仅在同一决策内对完全相同的输入复用先验。PUCT 仍用当前节点重新排序。
    if hasattr(updates, "cached_prior"):
        prior = updates.cached_prior(planner, matrix, heads)
    else:
        prior = planner.C.prior(matrix, heads=heads)
    if hasattr(planner, "grid_rules"):
        weights = planner.grid_rules.direction_weights(graph.exp, directions)
        prior = (prior.log() + prior.new_tensor(weights).log()).softmax(0)
    if planner.c.paired_feedback:
        if old:
            # 旧值是绝对轨迹回报，仅作为有界的先验修正，不混入新的成对收益。
            history = [old.get(d, (0, 0)) for d in context[2]]
            bias = prior.new_tensor([w / (1 + n) for n, w in history])
            prior = (prior.log() + bias).softmax(0)
            planner.metrics["legacy_prior_hits"] += 1
        coefficient = planner.c.puct_exploration if planner.explore else 0.0
        scores, ranked = node.rank(prior, planner.c.search_budget, coefficient)
    else:
        scores, ranked = node.legacy_rank(prior, planner.c.search_budget)
    direction, target = top_blend(planner.c, directions, scores, ranked)
    reference = None
    if planner.c.paired_feedback:
        # 对照方向必须在融合组之外，避免一份访问同时得到正负两份奖励。
        reference = next(((i, directions[i]) for i in ranked.tolist() if target[i] == 0), None)
    return Credit(node, features, heads, target, direction, reference, matrix)


def settle(planner, pending, reward):
    """仅供 R136 及更早版本复现。将窗口回报按发生顺序逐条更新。"""
    for credit in pending:
        node, target = credit.node, credit.target
        node.update(target, reward)
        x = credit.matrix if credit.matrix is not None else credit.features.matrix
        heads = credit.heads
        # 零回报只累计访问量。非零回报通过符号强化或抑制所选方向。
        if reward:
            planner.C.update(x, target, reward, "real_outcome", heads=heads)
        if reward > 0:
            # 正回报再用更新后的访问分布训练一次。因此 C 更新次数可能多于方向记录数。
            visits = node.visits / node.visits.sum()
            planner.C.update(x, visits, 0.1 * reward, "returned_visit_target", heads=heads)
            planner.successful_directions.append(credit.direction / max(1, planner.c.max_exp))
    planner.metrics["real_C_returns"] += len(pending)
