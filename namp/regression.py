"""先冻结所有前向链，再由粗到细逐层更新价值。"""

from . import policy, uncertainty
from .abstraction import Projection, similarity
from .diffusion import diffuse


def _match(projection, graph, index, parent_row, tau):
    # 只用有直接来源的规律匹配，避免把邻居插值得到的猜测逐层传回去。
    if parent_row.inferred:
        return None, 0.0
    matched, best = None, 0.0
    for j, row in enumerate(graph.rows[index]):
        if row.inferred:
            continue
        # 先把细层候选投影到父层坐标，再比较位移分布。两层的动作编号没有直接对应关系。
        confidence = similarity(projection.law(index, row.law), parent_row.law, tau)
        if confidence > best:
            matched, best = j, confidence
        if best == 1.0:
            break
    return matched, best


def _inherit(planner, graph, parent, selected, counts):
    """仅传递本轮已更新的父点。规律相似度和真实样本数调节融合权重。"""
    cfg = planner.c
    project = planner.increment.projection if hasattr(planner, "increment") else Projection
    projection = project(graph.law_view(), parent.exp)
    inherited = {}
    for i, point in enumerate(graph.points):
        # i 是细图编号，j 是同一位置在父图的编号。只有本轮已有选择记录的父点才能传值。
        j = parent.point_ix.get(projection.mapped[i])
        if j not in selected:
            continue
        parent_row = parent.rows[j][selected[j]]
        if getattr(planner, "memory", None) is not None:
            if parent.dead(j) or graph.dead(i):
                continue
            if (
                not hasattr(graph, "variance")
                and graph.assigned(i)
                and graph.read(i) * parent.read(j) < 0
            ):
                planner.metrics["sign_conflicts"] += 1
                continue
        match, confidence = _match(projection, graph, i, parent_row, cfg.law_tau)
        if match is None:
            continue
        inherited[i] = match
        if hasattr(graph, "variance"):
            uncertainty.inherit(planner, graph, i, parent, j, confidence, counts[point])
            continue
        # 真实证据越多，已有细层 V 就越值得保留。已有值时父值占比为 alpha × (1 − p)。
        # 首次赋值直接写入 scale_decay × 父值，具体分支见 Model.assign。
        alpha = confidence / (1 + cfg.evidence_rate * counts[point])
        graph.assign(i, cfg.scale_decay * parent.read(j), 1 - alpha * (1 - cfg.value_fusion_p))
    return inherited


def coarse_to_fine(planner, levels):
    # 阶段一  从细到粗保存每张图的前向链。先固定行为与展开顺序，避免回传一半又换链。
    passes = []
    for graph in levels:
        chain = diffuse(planner, graph)
        # 只核对生成抽象行为时的来源行号，不比较相邻尺度的概率分布。
        if passes and tuple(passes[-1][1]["selected"]) != graph.lower_selected_rows:
            raise RuntimeError("abstract law differs from its immediate source")
        passes.append((graph, chain))
    shared = hasattr(planner, "regions")
    counts = [None] * len(passes) if shared else policy.observed_counts(planner, levels)
    parent = None
    selected = {}
    # 阶段二  最粗图先算。之后每次先继承相邻粗层价值，再用当前层的链修正。
    observe = getattr(planner, "observe_backup", None)
    # A regional write is immediately visible at every scale. A second local
    # backup or a separate parent injection would mix the same evidence twice.
    memory = None if shared else getattr(planner, "memory", None)
    for (graph, chain), evidence in reversed(list(zip(passes, counts))):
        if memory is not None:
            backed = memory.prepare(planner, graph, chain, evidence)
        if observe:
            observe(levels, graph, "begin")
        if parent is not None and not shared:
            inherited = _inherit(planner, graph, parent, selected, evidence)
            # 未在当前层回传的点不能把刚继承的值继续送给下一层。
            selected = {} if memory is not None else inherited
            if observe:
                observe(levels, graph, "inherit")
        values = None if hasattr(graph, "variance") else graph.values()
        # 尺度内从链尾往根回传。values 是本轮工作向量，graph.store 跨重建保存。
        # 两处同时更新，前一层计算 Q 时就能读到刚更新的后继 V。
        grouped = getattr(graph.store, "backup_layer", None)
        decay = getattr(graph, "tick_decay", planner.layer_decay)
        for depth, layer in reversed(list(enumerate(chain["paths"]))):
            if grouped is not None:
                grouped(graph, chain["layers"][depth], planner.c, decay)
                if observe:
                    observe(levels, graph, str(depth))
                continue
            for i in layer:
                if hasattr(graph, "variance"):
                    selected[i] = uncertainty.backup(graph, i, planner.c, decay)
                    continue
                selected[i], incoming = graph.best_action(i, values)
                values[i] = graph.assign(i, incoming, planner.c.value_fusion_p)
            if observe:
                observe(levels, graph, str(depth))
        if memory is not None:
            memory.commit(planner, graph, backed)
        parent = graph
    policy.commit_visits(planner, passes)
    # 所有尺度都已处理完，到这里才算一次完整迭代。
    planner.metrics["complete_iterations"] += 1
    # 从细到粗记录回传所用链的实际深度。根点为第 0 层，不计入推演步数。
    return [len(chain["layers"]) - 1 for _, chain in passes]
