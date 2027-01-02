"""Precommit to a coarse destination and stress-test a few verified continuations."""

from math import sqrt

import numpy as np

from .continuity import Trial
from .deadline import Departure, GuardedPassage
from .joint_fast import SparseFaces, SparseFine
from .region_routes import Launch


def destination_scores(candidates, values, guided, risk):
    q = np.array(
        [v.value - risk * sqrt(v.variance) for v in (values[b] for b, _, _ in candidates)]
    )
    geometry = np.array([s for b, d, s in candidates])
    bonus = np.tanh((q - np.median(q)) / max(0.03, float(q.std())))
    return geometry + (0.65 if guided else 0) * bonus, q


def destination(candidates, values, guided, risk):
    if not candidates:
        return None
    scores, q = destination_scores(candidates, values, guided, risk)
    i = int(np.argmax(scores))
    b, d, _ = candidates[i]
    return b, d, float(q[i])


def stress_samples(p, options, wind=None, phase="repair_calls"):
    """Simulate each policy with common innovations after the same first action it proposed."""
    sim = p.boundary
    env = sim.env

    def length(t, f):
        return f.remaining if f else len(t.path)

    horizon = max(length(t, f) for t, f in options)
    if wind is None:
        wind = p.guidance.shocks(env.steps, horizon)
    draws = len(wind)
    if draws * sum(length(t, f) - 1 for t, f in options) > p.remaining_calls(env):
        return None
    # The first endpoint has already been measured at the root. A velocity
    # innovation changes the next control but not the current flight event.
    x = np.repeat([sim.state(p.root_predictions[t.path[0]]) for t, f in options], draws, axis=0)
    p.guidance.kick(x, np.tile(wind[:, 0], (len(options), 1)))
    gaps = np.array([p.guidance.clearance(s) for s in x])
    event = np.array([env.event(s) for s in x])
    lengths = np.repeat([length(t, f) for t, f in options], draws)
    calls = 0
    for i in range(1, horizon):
        active = np.flatnonzero((event == 0) & (lengths > i))
        if not len(active):
            break
        actions = []
        for j in active:
            t, f = options[j // draws]
            actions.append(f.action(p.guidance, x[j], i) if f else t.path[i])
        next_states = env.predict_many(x[active], actions)
        p.metrics["batch_launches"] += 1
        calls += len(active)
        for key in ("oracle_samples", "batch_queries", phase):
            p.metrics[key] += len(active)
        p.guidance.kick(next_states, wind[active % draws, i])
        x[active] = next_states
        event[active] = [env.event(s) for s in next_states]
        gaps[active] = np.minimum(gaps[active], [p.guidance.clearance(s) for s in next_states])
    outcome = event.reshape(len(options), draws)
    minimum = gaps.reshape(len(options), draws)
    return outcome, minimum, calls


def stress(p, options, *, capture=None):
    batch = stress_samples(p, options)
    if batch is None:
        return None
    outcome, minimum, calls = batch
    draws = outcome.shape[1]
    if capture is not None:
        capture.append(batch)
    scores = outcome.mean(axis=1) + 0.25 * np.clip(minimum, 0, 1).mean(axis=1)
    best = int(np.argmax(scores))
    use = best if scores[best] - scores[0] > 0.12 else 0
    return dict(
        calls=calls,
        draws=draws,
        choice=use,
        scores=scores.tolist(),
        wins=(outcome > 0).sum(axis=1).tolist(),
        losses=(outcome < 0).sum(axis=1).tolist(),
        margins=np.clip(minimum, 0, 1).mean(axis=1).tolist(),
        roots=[t.path[0] for t, f in options],
    )


class DistantPassage(GuardedPassage):
    model_type = SparseFine
    coarse_model_type = SparseFaces
    commit_first = False

    def __init__(self):
        super().__init__()
        self.new = {}

    def screen(self, p):
        p.audit = {}
        if p.target_mode:
            p.regions.hints.clear()
        return super().screen(p)

    def lock(self, p, candidates):
        return destination(
            candidates, p.regions.hints, p.target_mode == "value", p.c.risk_weight
        )

    def repair(self, p, rows, safe, trials, left):
        extra = super().repair(p, rows, safe, trials, left)
        if not p.target_mode or not safe or left < 4:
            return extra
        sim = p.boundary
        x = sim.state(p.plan_root)
        candidates = p.guidance.forward(x, p.regions.hints)
        log = p.audit
        log.update(eligible=len(candidates))
        locked = self.lock(p, candidates)
        if not locked:
            return extra
        box, near, q = locked
        ids = {rows[j].action: j for j in safe}
        if p.remaining_calls(sim.env) < 4 * len(ids) + 4 * (left - 2):
            return extra
        # The target is immutable and precedes generation of all additional routes.
        options = [
            Launch(a, Departure(left - 1, s, (3 * left + 7) // 8 - 1, min(2, left // 6), 0.72))
            for a in ids
            for s in (-1, 1)
        ]
        before = p.metrics["repair_calls"]
        prefix = self.forecast(p, options, "repair_calls", depth=2)
        live = [t for t in prefix if len(t.path) == 2 and not t.failed and not t.hit]
        log.update(
            target=(box.lo, box.hi),
            near=near,
            q=q,
            offered=len(options),
            live=len(live),
            adopted=-1,
            pool=(
                tuple(ids),
                [t.path for t in live],
                [
                    (b.lo, b.hi, p.regions.hints[b].value, p.regions.hints[b].variance)
                    for b, d, s in candidates
                ],
            ),
            routes=[],
        )
        chosen = []
        if live:
            states = [sim.state(t.handle) for t in live]
            distance = p.guidance.approach(states, box, p.h, left)
            priority = distance - 0.25 * np.array([p.guidance.margin(s) for s in states])
            for side in (-1, 1):
                indices = [i for i, t in enumerate(live) if t.policy.side == side]
                chosen.extend(sorted(indices, key=lambda i: priority[i])[:2])
        result = self.forecast(p, [live[i].policy for i in chosen], "repair_calls")
        for idx, t in zip(chosen, result, strict=True):
            h = p.plan_root
            path = []
            for a in t.path:
                h = self.targets[h, a]
                path.append(sim.env.feat(sim.state(h)))
            slot = len(log["routes"])
            log["routes"].append((idx, t.hit, box, path, t.path[0]))
            if t.failed or not t.hit:
                continue
            trial = Trial(
                ids[t.path[0]],
                left,
                "repair",
                path=t.path,
                state=sim.state(t.handle),
                handle=t.handle,
                hit=True,
                side=t.policy.side,
                clearance=t.gap,
            )
            self.repairs[id(trial)] = t.policy
            self.new[id(trial)] = slot
            extra.append(trial)
        log["cost"] = p.metrics["repair_calls"] - before
        return extra

    def alternatives(self, p, hits, q, report):
        # Ask the original selector for its favorite and up to two backups,
        # without counting any of these provisional choices as executed.
        roomy = [t for t in hits if t.clearance >= p.thresholds.gap]
        remaining = roomy or hits
        options = []
        metrics = p.metrics
        try:
            p.metrics = metrics.copy()
            while remaining and len(options) < 3:
                scratch = report.copy()
                t = super().select_hit(p, remaining, q, scratch)
                options.append((t, scratch.get("policy")))
                remaining = [u for u in remaining if u.path != t.path]
        finally:
            p.metrics = metrics
        return options

    def wind_check(self, p, options):
        return stress(p, options)

    def select_hit(self, p, hits, q, report):
        if p.robust and len(hits) > 1:
            options = self.alternatives(p, hits, q, report)
            if len(options) > 1:
                audit = self.wind_check(p, options)
                if audit:
                    p.audit["wind"] = audit
                    # A promoted first option can itself be a new action.
                    if audit["choice"] or self.commit_first:
                        hits = [options[audit["choice"]][0]]
        best = super().select_hit(p, hits, q, report)
        if id(best) in self.new:
            p.audit["adopted"] = self.new[id(best)]
        return best
