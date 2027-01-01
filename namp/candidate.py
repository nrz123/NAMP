"""Re-evaluate the current weighted control before committing the next fine pass."""

import numpy as np

from . import policy
from .dynamics import graph_node
from .weighted import eligible_scores, final_control


def source(p, action):
    """Use the predicted physical successor. This never launches a dynamics query."""
    sim = p.boundary
    target = p.root_predictions[action]
    if sim.event(target):
        return "terminal"
    return p.regions.view(p.fine_exp).provenance(graph_node(sim, target))


def shortlist(p, q):
    """The same safety mask, stable ordering, top-k and gap as ActionBlend."""
    q = eligible_scores(p, p.regions.view(p.fine_exp), q)
    order = []
    for j in np.argsort(-q, kind="stable").tolist():
        if not np.isfinite(q[j]):
            break
        if order and q[order[0]] - q[j] > p.action_blend.gap:
            break
        order.append(j)
        if len(order) == p.action_blend.top_k:
            break
    return order


def select(preview, candidates, actions, pending, missing):
    """Prefer a live inherited preview, then its highest ranked inherited contributor."""
    for j in dict.fromkeys([preview, *candidates]):
        if pending[j] > 0 and not missing[j]:
            return actions[j], "preview" if j == preview else "contributor"
    return None, None


def schedule(p, graph, passes, attempts):
    """Record the common 3-pass representative scores and choose one pinned action."""
    entry = passes[-1]
    n = len(p.actions)
    base = len(passes) == p.c.value_iterations
    if not base:
        action = entry["target"]
        assert action == passes[-2]["request"][1]
        entry["outcome"] = source(p, action)
        assert graph.rows[graph.root][graph.root_choice].action == action
    if not base and len(passes) == p.c.value_iterations + p.c.root_extra_iterations:
        return None
    scores, risk = p._root_scores(graph, entry["missing"])
    q = scores[:n].tolist()
    if base:
        entry["initial_q"] = q
        entry["initial_inherited"] = [
            int(a > 0 and b == 0)
            for a, b in zip(entry["pending"][:n], entry["missing"][:n], strict=True)
        ]
    if p.prioritize_inherited:
        # This is the actual post-backup blend. Its trial is charged to this
        # decision and shared with fine.model if the continuous action is pinned.
        g, _, _, chosen, _ = final_control(p, graph, scores, risk)
        actions = [row.action for row in g.rows[g.root]]
        if actions[chosen] in getattr(getattr(p, "increment", None), "supported", ()):
            # Full base passes have completed. The selected control already
            # has a continuous route to an absorbing positive state.
            entry["supported_preview"] = actions[chosen]
            p.metrics["supported_previews"] += 1
            return None
        missing = policy.root_missing(g)
        pending = policy.root_pending(g)
        conflict = getattr(p, "conflict_priority", None)
        if conflict is None and not any(pending):
            return None
        candidates = shortlist(p, q)
        action = conflict(p, g, chosen, candidates, attempts) if conflict else None
        if action is not None:
            reason = "conflict"
        elif not any(pending):
            return None
        else:
            action, reason = select(chosen, candidates, actions, pending, missing)
        entry["preview"] = actions[chosen]
        if action is None and pending[chosen] > 0:
            action, reason = actions[chosen], "unscored_preview"
        if action is None and getattr(getattr(p, "focus", None), "priority_only", False):
            # Keep supplementary passes for competitive controls. A lower
            # ranked unvisited control alone cannot justify a full rebuild.
            p.metrics["weak_requests_skipped"] += 1
            return None
        if action is None:
            action = policy.next_root_action(g, pending, n, attempts)
            reason = "fallback"
    else:
        action = policy.next_root_action(graph, entry["pending"], n, attempts)
        reason = "original"
    if action is not None:
        entry["request"] = (reason, action, source(p, action))
    return action
