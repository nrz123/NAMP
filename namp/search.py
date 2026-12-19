"""C 网络输入、候选方向生成、PUCT 选择和方向融合。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import softmax

from .abstraction import abstract_model
from .attention import SparseChain, output_heads
from .diffusion import diffuse

if TYPE_CHECKING:
    from .planner import Planner


@dataclass(frozen=True)
class Blend:
    indices: tuple[int, ...]
    weights: tuple[float, ...]
    direction: tuple[int, ...]


def final_scores(node):
    """以相对于本次最高先验的分数为一份初始证据，再按访问量融合实际回报。"""
    prior = node["prior"]
    # 分数 = (累计回报 + 相对先验) / (访问量 + 1)。历史访问越多，单份先验影响越小。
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
        # 单位向量点积就是余弦相似度。新方向要与已入组的每个方向都足够接近。
        if all(float(v @ u) + 1e-12 >= cfg.fuse_cos for u in unit):
            group.append(i)
            unit.append(v)
        if len(group) == cfg.fuse_top_k:
            break
    if len(group) < 2:
        return None
    weights = softmax((scores[group] - scores[best]) / cfg.fuse_temperature)
    # 按得分权重对各维粗化增量取平均。融合的是尺度方向，真实控制量由细图另选。
    mean = weights @ np.asarray(directions)[group]
    # 各轴独立就近量化，保持对称轴一致。半格平局遵循格点坐标规则。
    discrete = np.floor(mean + 0.5).astype(int)
    return Blend(
        tuple(int(i) for i in group),
        tuple(weights.tolist()),
        tuple(discrete.tolist()),
    )


def candidates(planner: Planner, exp):
    """生成单轴与组合轴的一、二级增量。积累正反馈后保留一个轮换探索名额。"""
    # exp 记录每维已经粗化了几级。方向是指数增量，例如 (0, 1) 只把第二维格长翻倍。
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
    # 已有足够正回报记录时，优先尝试靠近近期成功方向的候选，并轮换保留一个探索位置。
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
# 保存这次方向决策的上下文和目标分布。直到真实轨迹窗口关闭，才能知道该选择的回报。
class Credit:
    node: dict
    features: SparseChain
    target: np.ndarray
    direction: np.ndarray


def _choose(planner, graph, features, directions):
    """按 PUCT 入围，再按历史回报和先验排序。建图推迟到方向确定后。"""
    # 只有尺度、稀疏概率快照和有序候选集都相同，历史统计的每个下标才能对应当前方向。
    context = (tuple(graph.exp), features, tuple(map(tuple, directions)))
    if context not in planner.tree:
        heads = output_heads(directions, graph.exp < planner.c.max_exp)
        planner.tree[context] = dict(
            n=np.zeros(len(directions)), w=np.zeros(len(directions)), output={"heads": heads}
        )
    node = planner.tree[context]
    if node.pop("restored", False):
        planner.metrics["restored_puct_context_hits"] += 1
    prior = planner.C.prior(features.matrix, **node["output"])
    node["prior"] = prior
    n, w = node["n"], node["w"]
    # n[i] 是方向 i 的累计访问量，w[i] 是累计回报。未访问时平均回报暂记为 0。
    means = np.divide(w, n, out=np.zeros_like(w), where=n > 0)
    # PUCT 入围分 = 平均回报 + 探索项。先验高、历史访问少的方向有更多试探机会。
    priority = means + 1.4 * prior * np.sqrt(1 + n.sum()) / (1 + n)
    # 两次稳定排序保留原来的同分优先级，未入选的方向不产生建图开销。
    shortlist = np.argsort(-priority, kind="stable")[: planner.c.search_budget]
    # 入围后按历史回报和相对先验重新排序。探索项只影响哪些方向能够入围。
    scores = final_scores(node)
    ranked = sorted(shortlist, key=lambda i: -scores[i])
    blend = top_blend(planner.c, directions, scores, ranked)
    direction = directions[ranked[0]] if blend is None else np.array(blend.direction)
    # target 记录一次访问如何分配。若融合结果恰好等于入围方向，就全部记到该方向。
    target = np.zeros_like(n)
    for i in ranked:
        if np.array_equal(direction, directions[i]):
            target[i] = 1.0
            break
    else:
        # 仅融合产生全新方向时才分摊访问量。
        target[list(blend.indices)] = blend.weights
    return Credit(node, features, target, direction)


def select_path(planner, finest):
    levels, credits = [finest], []
    planner.metrics["direction_searches"] += 1
    # 一次 select_path 可连续确定多个粗尺度。下一次选择用的是刚建好的粗图自己的链。
    for _ in range(planner.c.max_scales - 1):
        graph = levels[-1]
        directions = candidates(planner, graph.exp)
        if not directions:
            break
        chain = diffuse(planner, graph)
        features = SparseChain.from_chain(graph, chain, planner.c.c_window)
        credit = _choose(planner, graph, features, directions)
        # 复用生成 C 输入时选中的下层规律，确保用于选方向的链与投影来源一致。
        view = graph.law_view(chain["selected"])
        levels.append(abstract_model(planner, view, graph.exp + credit.direction))
        credits.append(credit)
    return levels, credits


def settle(planner, pending, reward):
    """窗口关闭时统一更新访问统计、累计回报、C 网络和成功方向历史。"""
    for credit in pending:
        node, target = credit.node, credit.target
        # 例如融合得到新方向，权重为 [0.7, 0.3]，窗口回报为 0.5。
        # 两项访问量分别增加 0.7、0.3，累计回报分别增加 0.35、0.15。
        node["n"] += target
        node["w"] += reward * target
        x = credit.features.matrix
        # 零回报也累计访问量。非零回报按符号强化或抑制所选方向。
        if reward:
            planner.C.update(x, target, reward, "real_outcome", **node["output"])
        if reward > 0:
            # 正回报时还用更新后的访问分布做一次小权重训练。因此 C 更新次数可能多于方向记录数。
            visits = node["n"] / node["n"].sum()
            planner.C.update(x, visits, 0.1 * reward, "returned_visit_target", **node["output"])
            planner.successful_directions.append(credit.direction / max(1, planner.c.max_exp))
    planner.metrics["real_C_returns"] += len(pending)
