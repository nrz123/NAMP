"""Continuous candidates from high-scoring representatives in direct planning."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .direct import DirectUpdates
from .dynamics import graph_node
from .graph import DEAD, FAIL, GOAL, action_key, event_of


@dataclass(frozen=True)
class ActionBlend:
    """Absolute Q gap and softmax temperature are independent of direction fusion."""

    top_k: int = 3
    gap: float = 0.05
    temperature: float = 0.06

    def __post_init__(self):
        if type(self.top_k) is not int or self.top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not isfinite(self.gap) or self.gap < 0:
            raise ValueError("gap must be finite and nonnegative")
        if not isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")

    def combine(self, actions, scores):
        """Return a control and the number of contributing actions. -inf masks failures."""
        if len(actions) != len(scores):
            raise ValueError("action and score counts disagree")
        q = np.asarray(scores, dtype=float)
        if q.ndim != 1 or np.isnan(q).any() or np.isposinf(q).any():
            raise ValueError("invalid scores")
        order = np.argsort(-q, kind="stable")[: self.top_k]
        if not len(order) or q[order[0]] == -np.inf:
            return None, 0
        best = q[order[0]]
        keep = order[q[order] >= best - self.gap]
        if len(keep) == 1:
            return tuple(actions[keep[0]]), 1
        w = np.exp((q[keep] - best) / self.temperature)
        w /= w.sum()
        control = w @ np.asarray([actions[i] for i in keep], dtype=float)
        return action_key(np.clip(control, -1, 1)), len(keep)


def representative_scores(planner, source, rows):
    """Same one-successor Q as the fine operator, prior to exploration and risk adjustment."""
    sim = planner.boundary
    store = planner.regions.view(planner.fine_exp)
    q = np.empty(len(rows))
    indices, points, weights = [], [], []
    for i, r in enumerate(rows):
        (edge,) = r.prob
        lab = edge[0]
        kind = event_of(lab)
        w = r.coefficient[lab]
        q[i] = -r.cost + r.rewards.get(edge, 0.0)
        if kind == FAIL or (kind == DEAD and planner.filter_self_loops):
            q[i] = -np.inf
        elif kind == GOAL:
            q[i] += w
        elif kind != DEAD:
            target = planner.increment.targets[source, r.action]
            points.append(graph_node(sim, target))
            indices.append(i)
            weights.append(w)
    if points:
        store.prepare(dict.fromkeys(points))
        q[indices] += np.asarray(weights) * store.gather(points)
        for i, k in zip(indices, points, strict=True):
            if store.anchor(k) == -1.0:
                q[i] = -np.inf
    return q


def _safe(sim, view, target):
    return sim.event(target) >= 0 and view.anchor(graph_node(sim, target)) != -1.0


def eligible_scores(planner, view, scores, rows=None):
    """Apply the same root mask to priority rollouts and final selection."""
    q = np.array(scores[: len(planner.actions)], dtype=float, copy=True)
    strict = getattr(planner, "filter_self_loops", False)
    for i, action in enumerate(planner.actions):
        if strict:
            row = rows[i] if rows is not None else planner.row_cache[planner.plan_root, action]
            if row.stopped:
                q[i] = -np.inf
                continue
        if not _safe(planner.boundary, view, planner.root_predictions[action]):
            q[i] = -np.inf
    return q


class WeightedUpdates(DirectUpdates):
    """Append at most one checked control per state before assembling its graph row."""

    def begin(self):
        super().begin()
        # The region field can change between passes. Only physics survives.
        self.blends = {}

    def representatives(self, planner, source):
        rows = super().representatives(planner, source)
        if source == planner.plan_root:
            if planner.root_target is not None and planner.root_target not in planner.actions:
                return rows  # fine.model will add the previously fixed control
        elif getattr(planner, "fit_root_only", False):
            return rows

        if source not in self.blends:
            self.blends[source] = self._proposal(planner, source, rows)
        extra = self.blends[source]
        if extra is not None:
            rows.append(extra)
        return rows

    def _proposal(self, planner, source, rows):
        q = representative_scores(planner, source, rows)
        # A non-root node may have a restricted set of measured controls.
        control, n = planner.action_blend.combine([r.action for r in rows], q)
        stats = planner.metrics
        stats["blend_evaluations"] += 1
        stats["blend_contributors"] += n
        if n <= 1 or control in planner.actions:
            return None

        # Test the average itself. Its contributors' outcomes cannot certify it.
        row = self.row(planner, source, control)
        target = self.targets[source, control]
        view = planner.regions.view(planner.fine_exp)
        if (planner.filter_self_loops and row.stopped) or not _safe(
            planner.boundary, view, target
        ):
            stats["blend_failures"] += 1
            return None
        stats["blend_candidates"] += 1
        if source == planner.plan_root:
            stats["blend_root_candidates"] += 1
        return row


def _fallback(actions, rows, scores, info):
    if rows is None:  # Historical runs without loop filtering.
        return int(np.argmax(scores))
    live = [i for i, row in enumerate(rows) if not row.stopped]
    if live:
        info["no_safe_move"] = True
        return max(live, key=scores.__getitem__)
    # An empty policy still needs a neutral simulator input.
    info["all_stopped"] = True
    return min(range(len(actions)), key=lambda i: np.linalg.norm(actions[i]))


def _rescore(planner, graph, candidate):
    """Score the proposed control in a temporary root, leaving the last pass intact."""
    base = graph.rows[graph.root][: len(planner.actions)]
    return rescore_root(planner, graph, base + [candidate])


def rescore_root(planner, graph, controls):
    """Apply the usual Q and risk operators to a temporary measured root."""
    from .direct import DirectModel
    from .policy import root_missing

    rows = graph.rows.copy()
    adjust = getattr(getattr(planner, "increment", None), "conditional_controls", None)
    rows[graph.root] = adjust(planner, controls) if adjust else controls
    model = type(graph) if getattr(planner.boundary, "exact_nodes", False) else DirectModel
    graph = model(graph.groups, rows, graph.exp, graph.points, None, graph.root)
    graph.stats = planner.metrics
    planner.attach_values(graph)
    scores, risk = planner._root_scores(graph, root_missing(graph))
    return graph, scores, risk


def final_control(planner, graph, scores, risk):
    """Mask representatives, test their average, then rank it against eligible controls."""
    actions = planner.actions
    n = len(actions)
    strict = getattr(planner, "filter_self_loops", False)
    rerank = getattr(planner, "rerank_blend", False)
    rows = graph.rows[graph.root][:n] if strict else None
    eligible = eligible_scores(planner, graph.regions, scores, rows)
    action, count = planner.action_blend.combine(actions, eligible)
    info = dict(contributors=count, action=action, rejected=False)
    if action is None:
        return graph, scores, risk, _fallback(actions, rows, scores, info), info

    if action in actions:
        chosen = actions.index(action)
        info["rejected"] = (strict or rerank) and not np.isfinite(eligible[chosen])
    else:
        chosen = n
        candidate = planner.increment.row(planner, planner.plan_root, action)
        info["rejected"] = (strict and candidate.stopped) or not _safe(
            planner.boundary, graph.regions, planner.root_predictions[action]
        )
        if not info["rejected"]:
            base = graph.rows[graph.root]
            if len(base) == n or base[n].action != action:
                graph, scores, risk = _rescore(planner, graph, candidate)

    if info["rejected"]:
        chosen = int(np.argmax(eligible))
    elif rerank:
        # A proposal can coincide with a representative, including one excluded
        # from the mean. Reuse its real score and break ties in original order.
        indices = np.flatnonzero(np.isfinite(eligible))
        best = int(indices[np.argmax(scores[indices])])
        info["proposal_score"] = float(scores[chosen])
        info["best_score"] = float(scores[best])
        if scores[best] >= scores[chosen]:
            chosen = best
        info["displaced"] = graph.rows[graph.root][chosen].action != action
    return graph, scores, risk, chosen, info
