"""精度搜索。规划时用 C 和 PUCT 选方向，走完一段真实轨迹才在 settle 中反馈。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .abstraction import abstract_model
from .attention import SparseChain, output_heads
from .diffusion import diffuse
from .puct import PUCT

if TYPE_CHECKING:
    from .planner import Planner


def candidates(planner: Planner, exp) -> np.ndarray:
    """每行是一个格长指数增量。例如 (0, 1) 只把第二维格长翻倍。"""
    available = np.flatnonzero(exp < planner.c.max_exp)
    if not len(available):
        return np.empty((0, planner.d), dtype=int)

    # 按原顺序列出全部可扩轴、除首轴外的组合、各单轴。再尝试一次跨两级。
    axes = np.eye(planner.d, dtype=int)[available]
    unit = np.vstack((axes.sum(axis=0), axes[1:].sum(axis=0), axes))
    unit = unit[unit.any(axis=1)]
    larger = np.minimum(2 * unit, planner.c.max_exp - exp)
    rows = np.vstack((unit, larger))
    # 多个方向触及指数上限后可能相同。保留首次出现顺序，旧树的下标才能对上。
    _, first = np.unique(rows, axis=0, return_index=True)
    directions = rows[np.sort(first)]

    history = planner.successful_directions
    if len(history) < 4 or len(directions) <= 5:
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


def _choose(planner, graph, features, directions):
    # 匹配完整上下文。即使两个节点的格长相同，首达概率不同也要分别统计。
    context = (tuple(graph.exp), features, tuple(map(tuple, directions)))
    if context not in planner.tree:
        planner.tree[context] = PUCT.empty(len(directions))
    node = planner.tree[context]
    if node.restored:
        planner.metrics["restored_puct_context_hits"] += 1
        node.restored = False

    # 同一节点再次出现时 C 可能已经学到了新信息，因此只复用历史统计，每次重算先验。
    heads = output_heads(directions, graph.exp < planner.c.max_exp)
    prior = planner.C.prior(features.matrix, heads=heads)
    scores, ranked = node.rank(prior, planner.c.search_budget)
    direction, target = top_blend(planner.c, directions, scores, ranked)
    return Credit(node, features, heads, target, direction)


def select_path(planner: Planner, finest, fine_chain):
    """每次真实决策只在首轮调用。后续迭代固定指数序列，沿用同一套格点坐标。"""
    levels, credits = [finest], []
    planner.metrics["direction_searches"] += 1
    for _ in range(planner.c.max_scales - 1):
        # 每次都以刚生成的图为起点，所以下一级看到的是当前精度的首达概率。
        graph = levels[-1]
        directions = candidates(planner, graph.exp)
        if not len(directions):
            break
        # 首次直接读取建细图时保存的链。以后每次都在刚生成的粗图上取链。
        chain = fine_chain if graph is finest else diffuse(planner, graph)
        features = SparseChain.from_chain(graph, chain, planner.c.c_window)
        credit = _choose(planner, graph, features, directions)
        # 只为最终方向建图。上层继承刚才扩散实际采用的下层规律。
        view = graph.law_view(chain["selected"])
        levels.append(abstract_model(planner, view, graph.exp + credit.direction))
        credits.append(credit)
    return levels, credits


def settle(planner, pending, reward):
    """一次窗口只计算一个真实回报，按发生顺序逐条更新，保持原有在线学习次序。"""
    for credit in pending:
        node, target = credit.node, credit.target
        node.update(target, reward)
        x, heads = credit.features.matrix, credit.heads
        # 零回报只累计访问量。非零回报通过符号强化或抑制所选方向。
        if reward:
            planner.C.update(x, target, reward, "real_outcome", heads=heads)
        if reward > 0:
            # 正回报再用更新后的访问分布训练一次。因此 C 更新次数可能多于方向记录数。
            visits = node.visits / node.visits.sum()
            planner.C.update(x, visits, 0.1 * reward, "returned_visit_target", heads=heads)
            planner.successful_directions.append(credit.direction / max(1, planner.c.max_exp))
    planner.metrics["real_C_returns"] += len(pending)
