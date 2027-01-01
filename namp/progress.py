"""Finite conditional root review for tasks with a signed pair of unit anchors."""

from math import log

import numpy as np

from .witness import measured_returns


def merit(planner, state):
    field = planner.regions
    pos, neg = field.anchor_decay.parts(
        planner.boundary.env.feat(state),
        field.anchors,
        field.anchor_distances,
        field.grid.domain,
    )
    # Log positive value preserves the incentive to move at long range.
    # A zero safety margin is unattractive even for a nearby goal.
    if hasattr(planner, "review_safety_power"):
        neg = -(abs(neg) ** planner.review_safety_power)
    return log(max(1e-12, pos)) + log(max(1e-12, 1 + neg))


def review(planner, graph, scores, chosen):
    """Rank physical continuations, without requiring each to change cells."""
    sim = planner.boundary
    env = sim.env
    stats = planner.metrics
    margin = getattr(planner, "goal_margin", None)
    pilots = getattr(planner, "pilot_cache", None)
    remaining = min(planner.c.depth, env.limit - env.steps)
    rows = graph.rows[graph.root]
    idle = (0.0,) * len(planner.actions[0])
    report = dict(original=rows[chosen].action, calls=0)
    if remaining < 1 or idle not in planner.actions:
        return chosen, report
    safe, states, immediate = {}, {}, []
    for j, row in enumerate(rows):
        h = planner.root_predictions[row.action]
        if sim.event(h) < 0:
            continue
        safe[j] = h
        if sim.event(h) > 0:
            immediate.append(j)
        elif planner.window.contains(env.feat(sim.state(h))):
            states[j] = sim.state(h)
    if not safe:
        stats["no_safe_control"] += 1
        return chosen, report
    stats["avoided_failure"] += int(chosen not in safe)

    def tie(j):
        return (scores[j] if np.isfinite(scores[j]) else -np.inf, j == chosen)

    def finish(j):
        if margin is not None:
            stats["fit_chosen"] += int(rows[j].action in planner.fit_controls)
        stats["review_changes"] += int(j != chosen)
        stats["stopped_chosen"] += int(rows[j].stopped)
        stats["partial_chosen"] += int(rows[j].action in planner.partial_controls)
        return j, report

    if immediate:
        stats["witness_decisions"] += 1
        report["witness"] = planner.layer_decay
        return finish(max(immediate, key=tie))
    if not states:
        stats["physical_fallbacks"] += 1
        report["fallback"] = True
        return finish(max(safe, key=lambda j: (rows[j].action == idle, tie(j))))
    gamma = planner.layer_decay
    proof = measured_returns(
        planner.plan_root,
        planner.row_cache,
        planner.increment.targets,
        sim.event,
        gamma,
        remaining,
    )
    margins = {}
    hits = {j: proof[rows[j].action] for j in states if rows[j].action in proof}
    report["measured"] = len(hits)
    stats["measured_first_steps"] += len(hits)
    active = list(states)
    rank_path = getattr(planner, "rank_path", None)
    history = [states] if rank_path else None
    # Only a measured (handle,control) is reusable. Equal cell IDs are
    # insufficient. New predictions stay out of the regional memory.
    targets = planner.increment.targets
    handles = {j: safe[j] for j in active}
    depth = 1
    horizon = min(planner.review_horizon, remaining)
    for t in range(2, horizon + 1):
        if not active or max(hits.values(), default=0) >= gamma ** (t - 1):
            break
        known = {
            j: targets[handles[j], idle]
            for j in active
            if j in handles and (handles[j], idle) in targets
        }
        missing = [j for j in active if j not in known]
        reused = {}
        if pilots:
            reused = {
                j: pilots[t, rows[j].action] for j in missing if (t, rows[j].action) in pilots
            }
            missing = [j for j in missing if j not in reused]
        if planner.remaining_calls(env) < len(missing):
            break
        next_states = {j: sim.state(h) for j, h in known.items()}
        stats["review_reused"] += len(known)
        if reused:
            next_states.update(reused)
            stats["pilot_replayed"] += len(reused)
        if missing:
            result = env.predict_many([states[j] for j in missing], [idle] * len(missing))
            next_states.update(zip(missing, result, strict=True))
            report["calls"] += len(missing)
            for key in ("oracle_samples", "review_calls", "batch_queries"):
                stats[key] += len(missing)
            stats["batch_launches"] += 1
        following = []
        for j in active:
            state = next_states[j]
            outcome = env.event(state)
            if outcome < 0:
                continue
            if not planner.window.contains(env.feat(state)):
                stats["review_window_stops"] += 1
                continue
            if outcome == 1:
                if margin is not None and gamma**t >= hits.get(j, 0):
                    margins[j] = margin(state)
                hits[j] = max(hits.get(j, 0), gamma**t)
            else:
                following.append(j)
        # Compare equally long tails only. A failed tail does not make
        # the initial action a physical failure under a different policy.
        if not following:
            break
        depth = t
        states = next_states
        if history is not None:
            history.append(states)
        handles = known
        active = following
    report["depth"] = depth
    if hits:
        pick = max(hits, key=lambda j: (hits[j], tie(j)))
        if margins:
            preferred = max(hits, key=lambda j: (hits[j], margins.get(j, 0.0), tie(j)))
            stats["margin_changes"] += int(preferred != pick)
            pick = preferred
        stats["witness_decisions"] += 1
        report["witness"] = hits[pick]
    elif rank_path is not None:
        pick = rank_path(planner, rows, scores, active, history, tie, report)
    else:

        def score(j):
            q = 0.0 if rows[j].stopped or not np.isfinite(scores[j]) else float(scores[j])
            return (merit(planner, states[j]) + planner.review_weight * q, tie(j))

        pick = max(active, key=score)
    return finish(pick)
