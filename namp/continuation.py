"""Finite, metered execution checks on physical states, outside regional backup."""

import numpy as np

from .witness import measured_returns


def potential(planner, state):
    f = planner.regions
    if f.anchor_decay is None:
        return 0.0
    return sum(
        f.anchor_decay.parts(
            planner.boundary.env.feat(state), f.anchors, f.anchor_distances, f.grid.domain
        )
    )


def review(planner, graph, scores, chosen):
    """Reuse exact first steps and test a neutral continuation of each safe action.

    A nominal goal is evidence only for this decision. No forecast writes
    regional values, advances the real environment, or consumes future wind.
    """
    sim = planner.boundary
    env = sim.env
    stats = planner.metrics
    remaining = min(planner.c.depth, env.limit - env.steps)
    rows = graph.rows[graph.root]
    idle = (0.0,) * len(planner.actions[0])
    report = dict(original=rows[chosen].action, calls=0)
    if remaining < 1 or idle not in planner.actions:
        return chosen, report
    # Stopped diffusion is not physical failure. If only stopped rows
    # are safe, use a measured fallback without expanding past the window.
    safe = {}
    eligible = {}
    for j, row in enumerate(rows):
        target = planner.root_predictions[row.action]
        if sim.event(target) < 0:
            continue
        safe[j] = target
        if (
            not row.stopped
            and np.isfinite(scores[j])
            and graph.regions.anchor(sim.point(target)) != -1.0
        ):
            eligible[j] = target
    if not eligible:
        if not safe:
            stats["no_safe_control"] += 1
            return chosen, report
        pick = max(
            safe, key=lambda j: (sim.event(safe[j]), rows[j].action == idle, j == chosen)
        )
        stats["physical_fallbacks"] += 1
        stats["avoided_failure"] += int(chosen not in safe)
        stats["review_changes"] += int(pick != chosen)
        report["fallback"] = True
        return pick, report
    if chosen not in eligible:
        stats["avoided_failure"] += int(chosen not in safe)
        chosen = max(eligible, key=lambda j: scores[j])
    gamma = planner.layer_decay
    proof = measured_returns(
        planner.plan_root,
        planner.row_cache,
        planner.increment.targets,
        sim.event,
        gamma,
        remaining,
    )
    hits = {j: proof[rows[j].action] for j in eligible if rows[j].action in proof}
    stats["measured_first_steps"] += len(hits)
    report["measured"] = len(hits)
    states = {j: sim.state(h) for j, h in eligible.items()}
    active = []
    for j, h in eligible.items():
        if sim.event(h) == 1:
            hits[j] = gamma
        else:
            active.append(j)
    # Never favor earlier indices by evaluating a truncated batch.
    ends = {}
    horizon = min(planner.review_horizon, remaining)
    for t in range(2, horizon + 1):
        if (
            not active
            or planner.remaining_calls(env) < len(active)
            or max(hits.values(), default=0) >= gamma ** (t - 1)
        ):
            break
        result = env.predict_many([states[j] for j in active], [idle] * len(active))
        report["calls"] += len(active)
        for key in ("oracle_samples", "review_calls", "batch_queries"):
            stats[key] += len(active)
        stats["batch_launches"] += 1
        following = []
        for j, state in zip(active, result, strict=True):
            outcome = env.event(state)
            if outcome < 0:
                ends[j] = -(gamma**t)
                continue
            if not planner.window.contains(env.feat(state)):
                ends[j] = gamma ** (t - 1) * potential(planner, states[j])
                stats["review_window_stops"] += 1
                continue
            if outcome == 1:
                hits[j] = max(hits.get(j, 0), gamma**t)
            else:
                states[j] = state
                following.append(j)
        active = following
        report["depth"] = t
    if hits:
        pick = max(hits, key=lambda j: (hits[j], scores[j], j == chosen))
        stats["witness_decisions"] += 1
        report["witness"] = hits[pick]
    elif report["calls"]:
        depth = report["depth"]
        for j in active:
            ends[j] = gamma**depth * potential(planner, states[j])
        pick = max(eligible, key=lambda j: (scores[j] + ends[j], j == chosen))
    else:
        pick = chosen
    stats["review_changes"] += int(rows[pick].action != report["original"])
    return pick, report
