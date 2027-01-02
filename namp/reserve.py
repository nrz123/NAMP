"""Physical alternatives and shared first-step disturbances for rolling decisions."""

import numpy as np

from .distant_routes import stress_samples
from .innovation import ConditionalRoot
from .risk_discovery import LocalDiscovery
from .rolling_recovery import Program


def alternatives(left, side, bias):
    # One short impulse and a return. Vary departure strength and arrival
    # time together. The original profiles always remain eligible.
    tuned = max(-1.8, min(1.8, side + 0.4 * bias))
    for a, lead in ((tuned, 0), (tuned, 3), (-1.25, 1), (1.25, 1), (-0.75, 3), (0.75, 3)):
        u = tuple(
            a if i < max(1, left // 5) else -0.5 * a if i < 2 * (left // 5) else 0.0
            for i in range(left - 1)
        ) + (0.0,)
        yield Program(u, min(left - 1, lead))


def trigger(rows, ids, secure, left):
    if not ids or secure or left < 3:
        return None
    _, n, gap, margin, _ = rows[ids[0]]
    if gap < 0.25:
        return "clearance"
    if n == left or (n == left - 1 and margin < 0.35):
        return "deadline"
    return None


def choose(rows, ids, draws, backups):
    if draws is None:
        return ids[0] if ids else -1
    scores = []
    support = []
    for j, (y, gap) in enumerate(draws):
        v = np.asarray(y, dtype=float)
        if backups is not None:
            # Both continuations start at the SAME perturbed endpoint. A
            # fallback is discounted because it must be selected afresh.
            fallback = np.array(backups[j][0])
            v += 0.6 * np.maximum(fallback - v, 0)
        scores.append(rows[ids[j]][0] + 0.24 * v.mean() + 0.12 * np.clip(gap, 0, 1).mean())
        support.append(max(y) > 0 or (backups is not None and max(backups[j][0]) > 0))
    j = int(np.argmax(scores))
    if not support[j] and rows[ids[j]][2] < 0.12:
        return -1
    return ids[j]


def pack(batch):
    y, gaps, calls = batch
    return [[a.tolist(), b.tolist()] for a, b in zip(y, gaps, strict=True)], calls


class ReserveReview(ConditionalRoot, LocalDiscovery):
    def extend_programs(self, p, left, side, bias, trials, templates, log):
        hits = [q for q in trials if q.hit and not q.failed]
        if left < 3 or len(hits) >= 2 and max(q.gap for q in hits) >= 0.18:
            return templates
        extra = [
            f
            for f in dict.fromkeys(alternatives(left, side, bias))
            if f not in templates and f != p.feedback
        ]
        if p.remaining_calls(p.boundary.env) < (len(extra) + 8) * left:
            return templates
        log["extra"] = len(extra)
        trials.extend(self.forecast(p, extra, "screen_calls"))
        return templates + tuple(extra)

    def select_route(self, p, hits, rows, ids, log, secure, left):
        reason = trigger(rows, ids, secure, left)
        log.update(reason=reason, backup=None)
        if reason and p.remaining_calls(p.boundary.env) >= 8 * left:
            env = p.boundary.env
            winds = p.guidance.paired_wind(env.s, left, reason == "deadline")
            options = [(hits[i], hits[i].policy) for i in ids]
            log["draws"], log["stress"] = pack(
                stress_samples(p, options, winds, "screen_calls")
            )
            # Re-evaluate the other feedback controller after the original
            # first control. Never transfer its independently observed win.
            if len(ids) == 2 and any(min(y) < 1 for y, _ in log["draws"]):
                fallback = [(q, options[1 - j][1]) for j, (q, _) in enumerate(options)]
                log["backup"], calls = pack(stress_samples(p, fallback, winds, "screen_calls"))
                log["stress"] += calls
        return choose(rows, ids, log["draws"], log["backup"])

    def screen(self, p):
        d = super().screen(p)
        if d is not None:
            return d
        env = p.boundary.env
        left = env.limit - env.steps
        z = p.audit.get("discovery")
        if z and self.original:
            # Grow only if there are competing witnesses with little room.
            secure = [g for _, g, s, m in z["hits"] if g >= 0.12 and (s >= 1 or m >= 0.35)]
            if len(secure) >= 2 and max(secure) < 0.24:
                self.final = (2, self.original[1], 4)
                z["final"] = self.final
        elif p.metrics["full"] and left <= 6:
            # The deadline limits how far a replan can pay off. Preserve all
            # three joint sweeps and the existing candidate scheduler.
            self.limits = self.original = self.final = (1, min(3, left), 3)
            self.last_pass = p.c.value_iterations
            p.audit["short"] = True
        return None

    def partition_model(self, p, lower, exp):
        graph = super().partition_model(p, lower, exp)
        if p.audit.get("short"):
            self.grown += 1
        return graph
