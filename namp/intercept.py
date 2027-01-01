"""Refine first controls from measured neutral tails within the existing review budget."""

import numpy as np

from .clock import ClockPassage
from .entry import EntryPassage
from .graph import action_key


def correction(endpoints, residual, damping, *, bound=None):
    """Fit the joint endpoint error from matched positive and negative probes.

    An unavailable pair supplies no column. The clipped result is only a
    proposal. It must be simulated and scored in the ordinary fine root.
    """
    if damping <= 0 or not np.isfinite(damping):
        raise ValueError("positive damping required")
    if not endpoints:
        return None
    n = len(next(iter(endpoints)))
    idle = (0.0,) * n
    if idle not in endpoints:
        return None
    base = residual(endpoints[idle])
    cols = []
    for u in np.eye(n):
        pos, neg = tuple(u), tuple(-u)
        if pos in endpoints and neg in endpoints:
            cols.append(0.5 * (residual(endpoints[pos]) - residual(endpoints[neg])))
        else:
            cols.append(np.zeros_like(base))
    jac = np.column_stack(cols)
    # Solve in the space of goal residuals, regardless of the control count.
    control = -jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(len(base)), base)
    if bound is not None:
        if not np.isfinite(bound) or bound <= 0:
            raise ValueError("positive proposal radius required")
        control /= max(1.0, np.linalg.norm(control) / bound)
    return action_key(np.clip(control, -1, 1))


def propose(planner, horizon):
    sim = planner.boundary
    env = sim.env
    idle = (0.0,) * len(planner.actions[0])
    handles = {a: planner.root_predictions[a] for a in planner.probe_actions}
    states = {
        a: sim.state(h)
        for a, h in handles.items()
        if not sim.event(h) and planner.window.contains(env.feat(sim.state(h)))
    }
    stats = planner.metrics
    targets = planner.increment.targets
    reserve = len(planner.partial_controls)
    for t in range(2, horizon + 1):
        if idle not in states or len(states) < 3:
            return
        known = {
            a: targets[handles[a], idle]
            for a in states
            if a in handles and (handles[a], idle) in targets
        }
        missing = [a for a in states if a not in known]
        if planner.remaining_calls(env) < len(missing) + reserve:
            return
        measured = {a: sim.state(h) for a, h in known.items()}
        if missing:
            batch = env.predict_many([states[a] for a in missing], [idle] * len(missing))
            measured.update(zip(missing, batch, strict=True))
            for k in ("oracle_samples", "review_calls", "pilot_calls", "batch_queries"):
                stats[k] += len(missing)
            stats["batch_launches"] += 1
            for a in missing:
                planner.pilot_cache[t, a] = measured[a]
        valid = {
            a: s
            for a, s in measured.items()
            if env.event(s) >= 0 and planner.window.contains(env.feat(s))
        }
        yield correction(
            valid, planner.goal_residual, planner.fit_damping, bound=planner.fit_bound
        )
        if any(env.event(s) > 0 for s in valid.values()):
            return
        states, handles = valid, known


class FitRoot:
    def refine_root(self, planner, graph, scores, risk):
        planner.pilot_cache = {}
        planner.fit_controls = ()
        planner.partial_controls = planner.fixed_controls
        sim = planner.boundary
        old = {r.action for r in graph.rows[graph.root]}
        horizon = min(planner.review_horizon, planner.c.depth, sim.env.limit - sim.env.steps)
        if horizon > 1 and not any(sim.event(planner.root_predictions[a]) > 0 for a in old):
            trials = dict.fromkeys(propose(planner, horizon))
            new = tuple(
                a
                for a in trials
                if a is not None and a not in old and a not in planner.fixed_controls
            )
            if new:
                planner.fit_controls = new
                planner.partial_controls = planner.fixed_controls[: -len(new)] + new
        result = super().refine_root(planner, graph, scores, risk)
        planner.metrics["fit_controls"] += sum(
            r.action in planner.fit_controls for r in result[0].rows[graph.root]
        )
        return result


class InterceptPassage(FitRoot, ClockPassage):
    """Measure joint proposals on the clocked model."""


class GuardedPassage(FitRoot, EntryPassage):
    """Measure joint proposals on the original R230 model."""
