"""先冻结所有前向链，再由粗到细逐层更新价值。"""

from . import policy
from .abstraction import Projection, similarity


def _match(projection, graph, index, parent_row, tau):
    if parent_row.inferred:
        return None, 0.0
    matched, best = None, 0.0
    for j, row in enumerate(graph.rows[index]):
        if row.inferred:
            continue
        confidence = similarity(projection.law(index, row.law), parent_row.law, tau)
        if confidence > best:
            matched, best = j, confidence
        if best == 1.0:
            break
    return matched, best


def _inherit(planner, graph, parent, selected, counts):
    """仅传递本轮已更新的父点。规律相似度和真实样本数调节融合权重。"""
    cfg = planner.c
    projection = Projection(graph.law_view(), parent.exp, planner.project_point)
    inherited = {}
    for i, point in enumerate(graph.points):
        j = parent.point_ix.get(projection.mapped[i])
        if j not in selected:
            continue
        parent_row = parent.rows[j][selected[j]]
        match, confidence = _match(projection, graph, i, parent_row, cfg.law_tau)
        if match is None:
            continue
        inherited[i] = match
        alpha = confidence / (1 + cfg.evidence_rate * counts[point])
        graph.assign(i, cfg.scale_decay * parent.read(j), 1 - alpha * (1 - cfg.value_fusion_p))
    return inherited


def coarse_to_fine(planner, levels, root):
    passes = []
    for graph in levels:
        planner.attach_values(graph, root)
        chain = planner.diffusion(graph, graph.scores(), root)
        if passes and tuple(passes[-1][1]["selected"]) != graph.lower_selected_rows:
            raise RuntimeError("abstract law differs from its immediate source")
        passes.append((graph, chain))
    counts = policy.observed_counts(planner, levels)
    parent = None
    selected = {}
    for (graph, chain), evidence in reversed(list(zip(passes, counts))):
        if parent is not None:
            selected = _inherit(planner, graph, parent, selected, evidence)
        values = graph.values()
        for layer in reversed(chain["paths"]):
            for i in layer:
                selected[i], incoming = graph.best_action(i, values)
                values[i] = graph.assign(i, incoming, planner.c.value_fusion_p)[2]
        parent = graph
    policy.commit_visits(planner, passes)
    planner.metrics["complete_iterations"] += 1
