"""Finite-horizon returns along measured, state-continuous fine paths."""

from collections import defaultdict

from .graph import GOAL, event_of


def measured_returns(root, rows, targets, event, decay, horizon, *, routes=None):
    """Match exact handles, never cell IDs. No additional dynamics calls.

    The caller supplies only this decision's measured fine rows. Refuse to
    cross a stopped edge or to continue through a physical terminal state.
    """
    if routes is not None:
        routes.clear()
    if horizon <= 0:
        return {}
    goals = []
    for (source, action), row in rows.items():
        label, _ = next(iter(row.prob))
        if event_of(label) == GOAL:
            target = targets[source, action]
            if event(target) == 1:
                goals.append(target)
    if not goals:
        return {}

    reverse = defaultdict(list)
    for (source, action), row in rows.items():
        edge = next(iter(row.prob))
        label, duration = edge
        target = targets[source, action]
        if duration != 1 or row.prob[edge] != 1 or len(row.prob) != 1:
            raise ValueError("expected a direct deterministic fine row")
        if event_of(label) == GOAL:
            if event(target) != 1:
                continue
        elif not row.front or target == root or event(target) != 0:
            continue
        reverse[target].append((source, action, row.rewards.get(edge, 0.0) - row.cost))

    # Each iteration adds exactly one measured control. The real task deadline
    # limits admissible paths even when the search depth is larger.
    frontier = dict.fromkeys(goals, 1.0)
    returns = {}
    tails = dict.fromkeys(goals, ()) if routes is not None else None
    for _ in range(horizon):
        previous = {}
        paths = {} if routes is not None else None
        for target, v in frontier.items():
            for source, action, immediate in reverse.get(target, ()):
                score = immediate + decay * v
                if source == root:
                    if score > returns.get(action, -float("inf")):
                        returns[action] = score
                        if routes is not None:
                            routes[action] = (action,) + tails[target]
                elif score > previous.get(source, -float("inf")):
                    previous[source] = score
                    if routes is not None:
                        paths[source] = (action,) + tails[target]
        if not previous:
            break
        frontier = previous
        tails = paths
    return returns
