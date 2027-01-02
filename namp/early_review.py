"""R242. Escalate a risky screen and generate continuations from backed-up roots."""

from math import isfinite, sqrt

import numpy as np

from .continuity import Trial
from .deadline import Departure
from .entry_choice import EntryChoice
from .refinement import RemainingControls
from .region_routes import Launch
from .rolling_faces import GrowingFaces, ReuseBallots, TimedGraph


def coarse_priority(states, boxes, values, h):
    """Discount a current coarse value by successor distance in fine-cell units."""
    x = np.asarray(states)[:, None, :]
    lo = np.asarray([b.lo for b in boxes])
    hi = np.asarray([b.hi for b in boxes])
    distance = np.linalg.norm(np.maximum(0, np.maximum(lo - x, x - hi)) / h, axis=2)
    q = np.asarray(values)
    centered = np.tanh((q - np.median(q)) / max(0.03, float(q.std())))
    # Use the closest boxes. A remote high-value region cannot outvote
    # local evidence. Vanishing support makes the regional term neutral.
    support = np.exp(-0.5 * distance**2)
    return (support @ centered) / np.maximum(1.0, support.sum(axis=1))


class WarningReview(TimedGraph, EntryChoice):
    def __init__(self):
        super().__init__()
        self.alert = None
        self.reserved = {}

    def screen(self, p):
        decision = super().screen(p)
        if decision is None:
            return None
        sim = p.boundary
        env = sim.env
        info = decision.verification["screen"]
        f = info["policy"]
        h = min(5, f.remaining)
        if h < 3 or env.steps - p.last_warning < 3 or not p.guidance.nearby(env.s, h):
            return decision
        before = p.metrics["screen_calls"]
        t = self.forecast(p, [f], "screen_calls", depth=h)[0]
        states = []
        handle = p.plan_root
        for a in t.path:
            handle = self.targets[handle, a]
            states.append(sim.state(handle))
        if t.failed:
            slack, at, gap = -1.0, len(states) + 1, None
        elif len(states) >= 2:
            slack, at, gap = p.guidance.risk(states, p.expected, env.s)
        else:
            return decision
        alert = slack <= 0
        p.audit["preview"] = dict(
            depth=h,
            at=at,
            gap=gap,
            slack=slack,
            alert=alert,
            calls=p.metrics["screen_calls"] - before,
            mode=info["mode"],
            first=decision.action,
        )
        if not alert:
            return decision
        # The fast proposal never executed. Remove only its selection flags.
        p.metrics[info["mode"]] -= 1
        p.metrics["screen_hits"] -= int(info["hit"])
        p.metrics["early_choice"] -= int(bool(getattr(f, "lead", 0)))
        self.alert = f
        p.last_warning = env.steps
        return None

    def refine_root(self, p, graph, scores, risk):
        g, q, r = super().refine_root(p, graph, scores, risk)
        self.ranks = q
        return g, q, r

    def repair(self, p, rows, safe, trials, left):
        extra = super().repair(p, rows, safe, trials, left)
        sim = p.boundary
        ids = {rows[j].action: j for j in safe}
        options = []
        if self.alert is not None and self.alert.action(p.guidance, sim.env.s) in ids:
            options.append(("screen", self.alert))
        # Reserve one complete trajectory per turn direction, even when
        # no distant box survived the forward-distance cutoff.
        if left >= 4 and p.regions.hints:
            ranked = sorted(
                (j for j in safe if not rows[j].stopped and isfinite(self.ranks[j])),
                key=lambda j: -self.ranks[j],
            )
            if ranked:
                bank = p.regions.hints
                states = [sim.env.feat(sim.state(safe[j])) for j in ranked]
                bonus = coarse_priority(
                    states,
                    list(bank),
                    [v.value - p.c.risk_weight * sqrt(v.variance) for v in bank.values()],
                    p.h,
                )
                best = max(
                    range(len(ranked)), key=lambda i: self.ranks[ranked[i]] + 0.15 * bonus[i]
                )
                a = rows[ranked[best]].action
                p.audit["regional"] = dict(
                    index=int(best),
                    adjustment=float(0.15 * bonus[best]),
                    choices=len(ranked),
                    initial=rows[ranked[0]].action,
                )
                for sign in (-1, 1):
                    tail = Departure(
                        left - 1, sign, max(1, (left + 3) // 5), min(1, left // 6), 0.50
                    )
                    options.append(("value", Launch(a, tail)))
                p.audit["root_q"] = float(self.ranks[ranked[best]])
        if not options or p.remaining_calls(sim.env) < sum(f.remaining for _, f in options):
            return extra
        start = p.metrics["repair_calls"]
        verified = self.forecast(p, [f for _, f in options], "repair_calls")
        log = p.audit["additional"] = dict(
            routes=[], adopted=-1, calls=p.metrics["repair_calls"] - start
        )
        for (src, f), t in zip(options, verified, strict=True):
            first = f.action(p.guidance, sim.env.s)
            i = len(log["routes"])
            log["routes"].append([src, first, len(t.path), int(t.hit)])
            if not t.hit or t.failed:
                continue
            trial = Trial(
                ids[first],
                f.remaining,
                "repair",
                path=t.path,
                state=sim.state(t.handle),
                handle=t.handle,
                hit=True,
                side=f.side,
                clearance=t.gap,
            )
            self.repairs[id(trial)] = f
            self.reserved[id(trial)] = i
            extra.append(trial)
        return extra

    def select_hit(self, p, hits, q, report):
        best = super().select_hit(p, hits, q, report)
        if id(best) in self.reserved:
            p.audit["additional"]["adopted"] = self.reserved[id(best)]
        return best


class OtherBlock(ReuseBallots, RemainingControls):
    pass


class IncrementalReview(ReuseBallots, WarningReview):
    coarse_model_type = GrowingFaces

    def screen(self, p):
        self.store = p.face_evidence
        self.other = OtherBlock()
        self.other.store = p.extra_evidence
        return super().screen(p)
