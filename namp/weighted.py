"""Continuous candidates from high-scoring representatives in direct planning."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .direct import DirectUpdates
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
            points.append(sim.point(target))
            indices.append(i)
            weights.append(w)
    if points:
        store.prepare(dict.fromkeys(points))
        q[indices] += np.asarray(weights) * store.gather(points)
        for i, k in zip(indices, points, strict=True):
            if store.anchor(k) == -1.0:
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
            q = representative_scores(planner, source, rows)
            control, n = planner.action_blend.combine(planner.actions, q)
            planner.metrics["blend_evaluations"] += 1
            planner.metrics["blend_contributors"] += n
            extra = None
            if n > 1 and control not in planner.actions:
                # The averaged Q is never a substitute for the actual outcome.
                candidate = self.row(planner, source, control)
                target = self.targets[source, control]
                dest = planner.boundary.point(target)
                view = planner.regions.view(planner.fine_exp)
                if (
                    (planner.filter_self_loops and candidate.stopped)
                    or planner.boundary.event(target) < 0
                    or view.anchor(dest) == -1.0
                ):
                    planner.metrics["blend_failures"] += 1
                else:
                    extra = candidate
                    planner.metrics["blend_candidates"] += 1
                    if source == planner.plan_root:
                        planner.metrics["blend_root_candidates"] += 1
            self.blends[source] = extra
        extra = self.blends[source]
        if extra is not None:
            rows.append(extra)
        return rows


def final_control(planner, graph, scores, risk):
    """Use post-backup representative scores to choose the actual control."""
    from .direct import DirectModel
    from .policy import root_missing

    n = len(planner.actions)
    eligible = scores[:n].copy()
    view = graph.regions
    sim = planner.boundary

    def unsafe(action):
        h = planner.root_predictions[action]
        return sim.event(h) < 0 or view.anchor(sim.point(h)) == -1.0

    strict = getattr(planner, "filter_self_loops", False)
    rerank = getattr(planner, "rerank_blend", False)
    if strict:
        rows = graph.rows[graph.root][:n]
    for j, a in enumerate(planner.actions):
        if (strict and rows[j].stopped) or unsafe(a):
            eligible[j] = -np.inf
    action, count = planner.action_blend.combine(planner.actions, eligible)
    info = dict(contributors=count, action=action, rejected=False)
    if action is None:
        if not strict:
            chosen = int(np.argmax(scores))
        else:
            live = [j for j, row in enumerate(rows) if not row.stopped]
            if live:
                # Every moving control fails immediately. Do not re-admit a loop.
                chosen = max(live, key=scores.__getitem__)
                info["no_safe_move"] = True
            else:
                # The simulator requires an input even when the policy is empty.
                # A fixed neutral command bypasses both ranking and blending.
                chosen = min(range(n), key=lambda j: np.linalg.norm(planner.actions[j]))
                info["all_stopped"] = True
    elif action in planner.actions:
        chosen = planner.actions.index(action)
        if (strict or rerank) and not np.isfinite(eligible[chosen]):
            chosen = int(np.argmax(eligible))
            info["rejected"] = True
    else:
        candidate = planner.increment.row(planner, planner.plan_root, action)
        if (strict and candidate.stopped) or unsafe(action):
            chosen = int(np.argmax(eligible))
            info["rejected"] = True
        else:
            chosen = n
            base = graph.rows[graph.root]
            if len(base) == n or base[n].action != action:
                # The last pass may have evaluated a different average. Score
                # the final control itself without mutating that pass or its values.
                rows = graph.rows.copy()
                rows[graph.root] = base[:n] + [candidate]
                graph = DirectModel(
                    graph.groups, rows, graph.exp, graph.points, None, graph.root
                )
                graph.stats = planner.metrics
                planner.attach_values(graph)
                scores, risk = planner._root_scores(graph, root_missing(graph))
    if rerank and action is not None and not info["rejected"]:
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
