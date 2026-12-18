"""C 网络输入、候选方向生成、PUCT 选择和方向融合。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .abstraction import abstract_model
from .attention import SparseChain, output_heads

if TYPE_CHECKING:
    from .planner import Planner


@dataclass(frozen=True)
class Blend:
    indices: tuple[int, ...]
    weights: tuple[float, ...]
    continuous: tuple[float, ...]
    direction: tuple[int, ...]


def final_scores(node):
    """以相对于本次最高先验的分数为一份初始证据，再按访问量融合实际回报。"""
    prior = node["prior"]
    return (node["w"] + prior / prior.max()) / (node["n"] + 1.0)


def top_blend(cfg, directions, scores, ranked):
    """ranked 只含已通过门控的下标，首个候选始终是回退方向。"""
    best = ranked[0]
    group = []
    unit = []
    for i in ranked:
        if scores[i] < cfg.fuse_score or scores[best] - scores[i] > cfg.fuse_gap:
            break
        v = directions[i] / np.linalg.norm(directions[i])
        if all(float(v @ u) + 1e-12 >= cfg.fuse_cos for u in unit):
            group.append(i)
            unit.append(v)
        if len(group) == cfg.fuse_top_k:
            break
    if len(group) < 2:
        return None
    weights = np.exp((scores[group] - scores[best]) / cfg.fuse_temperature)
    weights /= weights.sum()
    mean = weights @ np.asarray(directions)[group]
    # 各轴独立就近量化，保持对称轴一致。半格平局遵循格点坐标规则。
    discrete = np.floor(mean + 0.5).astype(int)
    return Blend(
        tuple(int(i) for i in group),
        tuple(weights.tolist()),
        tuple(mean.tolist()),
        tuple(discrete.tolist()),
    )


def candidates(planner: Planner, exp):
    """生成单轴与组合轴的一、二级增量。积累正反馈后保留一个轮换探索名额。"""
    available = np.flatnonzero(exp < planner.c.max_exp)
    if not len(available):
        return []
    directions = []
    for axes in [available, available[1:], *[[j] for j in available]]:
        if not len(axes):
            continue
        delta = np.zeros(planner.d, int)
        delta[axes] = 1
        if not any(np.array_equal(delta, x) for x in directions):
            directions.append(delta)
    for delta in directions.copy():
        larger = np.minimum(2 * delta, planner.c.max_exp - exp)
        if not any(np.array_equal(larger, x) for x in directions):
            directions.append(larger)
    if len(planner.successful_directions) >= 4 and len(directions) > 5:
        center = np.mean(planner.successful_directions[-8:], axis=0)
        center /= max(np.linalg.norm(center), 1e-12)
        rank = sorted(
            range(len(directions)),
            key=lambda i: -float(center @ directions[i] / np.linalg.norm(directions[i])),
        )
        chosen, other = rank[:4], rank[4:]
        chosen.append(other[planner.branch % len(other)])
        directions = [directions[i] for i in chosen]
        planner.metrics["candidate_refinements"] += 1
    return directions


@dataclass(frozen=True)
class Credit:
    node: dict
    features: SparseChain
    target: np.ndarray
    direction: np.ndarray


def _choose(planner, graph, features, directions):
    """PUCT 确定试算顺序。只给实际选中的增量保留一笔待结算记录。"""
    context = (tuple(graph.exp), features, tuple(map(tuple, directions)))
    if context not in planner.tree:
        heads = output_heads(directions, graph.exp < planner.c.max_exp)
        planner.tree[context] = dict(
            n=np.zeros(len(directions)), w=np.zeros(len(directions)), output={"heads": heads}
        )
    node = planner.tree[context]
    if node.pop("restored", False):
        planner.metrics["restored_puct_context_hits"] += 1
    _, prior = planner.C.forward(features.matrix, **node["output"])
    node["prior"] = prior
    n, w = node["n"], node["w"]
    means = np.divide(w, n, out=np.zeros_like(w), where=n > 0)
    priority = means + 1.4 * prior * np.sqrt(1 + n.sum()) / (1 + n)
    view = graph.law_view()
    tried = {}
    for _ in range(min(planner.c.search_budget, len(directions))):
        i = int(np.argmax(priority))
        priority[i] = -np.inf
        tried[i] = abstract_model(planner, view, graph.exp + directions[i])
    scores = final_scores(node)
    ranked = sorted(tried, key=lambda i: -scores[i])
    blend = top_blend(planner.c, directions, scores, ranked)
    direction = directions[ranked[0]] if blend is None else np.array(blend.direction)
    target = np.zeros_like(n)
    for i in ranked:
        if np.array_equal(direction, directions[i]):
            target[i] = 1.0
            return tried[i], Credit(node, features, target, direction)
    # 取整产生全新方向时，按权重分摊一次访问量。
    target[list(blend.indices)] = blend.weights
    return abstract_model(planner, view, graph.exp + direction), Credit(
        node, features, target, direction
    )


def select_path(planner, finest, root):
    levels, credits = [finest], []
    planner.metrics["direction_searches"] += 1
    for _ in range(planner.c.max_scales - 1):
        graph = levels[-1]
        directions = candidates(planner, graph.exp)
        if not directions:
            break
        chain = planner.diffusion(graph, graph.scores(), root)
        features = SparseChain.from_chain(graph, chain, planner.c.c_window)
        candidate, credit = _choose(planner, graph, features, directions)
        levels.append(candidate)
        credits.append(credit)
    return levels, credits


def settle(planner, pending, reward):
    """窗口关闭时统一更新访问统计、累计回报、C 网络和成功方向历史。"""
    for credit in pending:
        node, target = credit.node, credit.target
        node["n"] += target
        node["w"] += reward * target
        x = credit.features.matrix
        if reward:
            planner.C.train(x, target, reward, "real_outcome", **node["output"])
        if reward > 0:
            visits = node["n"] / node["n"].sum()
            planner.C.train(x, visits, 0.1 * reward, "returned_visit_target", **node["output"])
            planner.successful_directions.append(credit.direction / max(1, planner.c.max_exp))
    planner.metrics["real_C_returns"] += len(pending)
