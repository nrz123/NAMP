"""Short, physically checked recoveries following full joint NAMP discovery."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .distant_routes import stress_samples
from .planner import Decision
from .protected import ProtectedReview


@dataclass(frozen=True)
class Program:
    lateral: tuple
    lead: int

    def __post_init__(self):
        if not 0 <= self.lead < self.remaining or any(
            not isfinite(y) or abs(y) > 2 for y in self.lateral
        ):
            raise ValueError("invalid maneuver")

    @property
    def remaining(self):
        return len(self.lateral)

    @property
    def side(self):
        return int(self.lateral[0] > 0) - int(self.lateral[0] < 0)

    @property
    def turning(self):
        return sum(y != 0 for y in self.lateral)

    def advance(self):
        if self.remaining > 1:
            return Program(self.lateral[1:], min(self.lead, self.remaining - 2))

    def action(self, guidance, state, index=0):
        if not 0 <= index < self.remaining:
            raise IndexError(index)
        return guidance.control(
            state,
            max(1, self.remaining - index - self.lead),
            self.lateral[index],
            tilt_limit=0.48,
        )

    def tolist(self):
        return ["program", self.lead, list(self.lateral)]


def programs(left, side, bias):
    """Cover both turn signs. Projected clearance and backed-up values add two variable turns."""

    def arc(a, b, c, lead):
        values = (a, b, c, 0.0, 0.0)
        lateral = tuple(values[5 * i // left] for i in range(left - 1)) + (0.0,)
        return Program(lateral, min(left - 1, lead))

    yield arc(0.0, 0.0, 0.0, 2)
    for sign in (-1, 1):
        yield arc(0.5 * sign, 0.0, 0.0, 1)
        yield arc(sign, sign, 0.0, 2)
        yield arc(1.7 * sign, sign, -sign, 2)
    tuned = min(2.0, max(-2.0, side + 0.65 * bias))
    yield arc(tuned, 0.45 * tuned, -0.3 * tuned, 2)
    yield arc(0.65 * tuned, -0.3 * tuned, 0.0, 1)


def merit(n, gap, margin, left):
    return gap + 0.10 * margin - 0.025 * n - 0.06 * (n == left) * (1 - margin)


def rank(rows):
    order = sorted(range(len(rows)), key=lambda i: -rows[i][0])
    if not order:
        return []
    top = order[0]
    second = next((i for i in order if rows[i][4] != rows[top][4]), None)
    return [top] if second is None else [top, second]


def winner(rows, ids, draws):
    if not ids:
        return -1
    chosen = ids[0]
    if draws is not None:
        score = [
            rows[i][0] + 0.18 * float(np.mean(y)) + 0.12 * float(np.clip(g, 0, 1).mean())
            for i, (y, g) in zip(ids, draws, strict=True)
        ]
        j = int(np.argmax(score))
        chosen = ids[j]
        if max(draws[j][0]) < 1 and rows[chosen][2] < 0.12:
            return -1
    return chosen


class RollingRecovery(ProtectedReview):
    trajectory_score = staticmethod(merit)

    def extend_programs(self, p, left, side, bias, trials, templates, log):
        return templates

    def select_route(self, p, hits, rows, ids, log, secure, left):
        env, g = p.boundary.env, p.guidance
        if ids and not secure and rows[ids[0]][2] < 0.22 and left >= 3:
            pair = [(hits[i], hits[i].policy) for i in ids]
            batch = stress_samples(p, pair, g.sequence(env.s, left), "screen_calls")
            if batch is not None:
                outcomes, minimum, calls = batch
                log.update(
                    draws=[[y.tolist(), h.tolist()] for y, h in zip(outcomes, minimum)],
                    stress=calls,
                )
        return winner(rows, ids, log["draws"])

    def after_observation(self, p):
        sim = p.boundary
        env = sim.env
        g = p.guidance
        left = env.limit - env.steps
        if p.regions.hints:
            p.preference = (env.steps, g.direction(env.s, p.regions.hints, p.c.risk_weight))
        # Never replace the original discovery decision with a local rollout.
        section = g.section(env.s, left) if p.metrics["full"] and left >= 2 else None
        if section is None or p.remaining_calls(env) < 14 * left:
            return super().after_observation(p)
        _, t, gap, side = section
        age = env.steps - p.preference[0]
        bias = p.preference[1] * max(0.0, 1 - age / 4)
        reserve = g.scale * t
        if gap > 0.27 + reserve and p.feedback and p.last_gap > 0.24:
            return super().after_observation(p)
        before = p.metrics["screen_calls"]
        log = dict(section=section, scale=g.scale, bias=bias, age=age, draws=None, stress=0)
        current = p.feedback
        trials = self.forecast(p, [current], "screen_calls") if current else []
        secure = bool(
            trials
            and trials[0].hit
            and trials[0].gap >= min(0.38, 0.21 + 0.7 * reserve)
            and (len(trials[0].path) < left or g.margin(sim.state(trials[0].handle)) >= 0.3)
        )
        templates = tuple(programs(left, side, bias)) if not secure else ()
        if not secure:
            variants = [f for f in templates if f != current]
            trials.extend(self.forecast(p, variants, "screen_calls"))
            templates = self.extend_programs(p, left, side, bias, trials, templates, log)
        hits = [q for q in trials if q.hit and not q.failed]
        rows = []
        for q in hits:
            n = len(q.path)
            m = float(g.margin(sim.state(q.handle)))
            rows.append(
                [float(self.trajectory_score(n, q.gap, m, left)), n, float(q.gap), m, q.path[0]]
            )
        ids = rank(rows)
        chosen = self.select_route(p, hits, rows, ids, log, secure, left)
        log.update(
            calls=p.metrics["screen_calls"] - before,
            count=len(trials),
            secure=secure,
            rows=rows,
            ids=ids,
            chosen=chosen,
            prior=bool(current),
            held=bool(current and trials[0].hit),
            sources=[-1 if q.policy == current else templates.index(q.policy) for q in hits],
        )
        if chosen < 0:
            # Keep all charged predictions in the original oracle ledger.
            # A rejected full route cannot be revived as a two-step prefix.
            p.skip_count = p.thresholds.skips
            d = super().after_observation(p)
            p.audit["roll"] = log
            return d
        q = hits[chosen]
        u = q.path[0]
        log["policy"] = q.policy.tolist()
        p.audit = {"roll": log}
        p.regions.hints.clear()
        p.route_log = None
        p.metrics["proposed"] += 1
        p.metrics["screen_hits"] += 1
        p.metrics["early_choice"] += int(bool(getattr(q.policy, "lead", 0)))
        info = dict(
            policy=q.policy, age=0, gap=q.gap, depth=len(q.path), hit=True, mode="proposed"
        )
        expected = sim.state(p.root_predictions[u]).copy()
        return Decision(
            p.plan_root, env.steps, u, [], [], [], dict(screen=info, expected=expected)
        )
