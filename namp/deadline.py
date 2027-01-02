"""Plan toward an earlier arrival, retaining real steps for drift and recovery."""

from dataclasses import dataclass, replace
from math import tanh

from .adaptive_routes import AdaptivePassage
from .continuity import Trial
from .route_feedback import Feedback


@dataclass(frozen=True)
class Departure(Feedback):
    """Turn, optionally countersteer, then home. Advance only after execution."""

    lead: int = 0
    strength: float = 1.0
    reverse: int = 0

    def __post_init__(self):
        super().__post_init__()
        if any(
            type(x) is not int for x in (self.lead, self.reverse, self.turning, self.remaining)
        ):
            raise ValueError("the schedule must use integer control steps")
        if not (
            0 <= self.lead < self.remaining
            and 0 <= self.reverse <= self.remaining - self.turning
        ):
            raise ValueError("invalid arrival or countersteering schedule")
        if not 0 < self.strength <= 2 or (self.reverse and not self.turning):
            raise ValueError("invalid lateral command")

    def action(self, guidance, state, index=0):
        if not 0 <= index < self.remaining:
            raise IndexError("feedback horizon exhausted")
        side = 0
        if index < self.turning:
            side = self.side * self.strength
        elif index < self.turning + self.reverse:
            side = -self.side * self.strength
        return guidance.control(
            state, max(1, self.remaining - self.lead - index), side, tilt_limit=0.48
        )

    def advance(self):
        if self.remaining == 1:
            return None
        side, turn, reverse = self.side, max(0, self.turning - 1), self.reverse
        if not turn:
            side, turn, reverse = (-side if reverse else 0), reverse, 0
        return replace(
            self,
            remaining=self.remaining - 1,
            side=side,
            turning=turn,
            reverse=reverse,
            lead=min(self.lead, self.remaining - 2),
        )

    def tolist(self):
        return [*super().tolist(), self.lead, self.strength, self.reverse]


def departures(guidance, state, left):
    yield Feedback(guidance.horizons(state, left)[0])
    if left >= 2:
        for side in (-1, 1):
            yield Departure(left, side, (3 * left + 7) // 8, min(2, left // 6))


def recovery(left, sides):
    """The three timed maneuvers for each root control share a common prefix."""
    lead = min(2, left // 6)
    turn = (3 * left + 7) // 8
    for side in sides:
        for strength in (1.0, 1.7):
            for duration, counter in (
                (turn, 0),
                (max(1, turn - 2), 0),
                (max(1, turn - 2), min(2, left - turn)),
            ):
                yield Departure(left, side, duration, lead, strength, counter)
    yield Departure(left, lead=lead)


class DeadlinePassage(AdaptivePassage):
    initial_policies = staticmethod(departures)
    recovery_policies = staticmethod(recovery)

    def forecast(self, p, policies, phase, depth=None):
        trials = super().forecast(p, policies, phase, depth)
        p.metrics["route_probes"] += len(trials)
        sim = p.boundary
        p.metrics["bound_escape"] += sum(
            t.failed
            and sim.event(t.handle) >= 0
            and not p.window.contains(sim.env.feat(sim.state(t.handle)))
            for t in trials
        )
        return trials

    def screen(self, p):
        d = super().screen(p)
        if d is not None:
            policy = d.verification["screen"]["policy"]
            p.metrics["early_choice"] += int(bool(getattr(policy, "lead", 0)))
        else:
            p.metrics["late_replan"] += int(p.boundary.env.limit - p.boundary.env.steps <= 3)
        return d

    def proposals(self, p):
        super().proposals(p)
        x = p.boundary.state(p.plan_root)
        left = min(p.c.depth, p.boundary.env.limit - p.boundary.env.steps)
        sides = (-1, 1)
        if left < 2:
            return
        roots = [f.action(p.guidance, x) for f in self.recovery_policies(left, sides)]
        pool = dict.fromkeys([*self.early, *roots, *self.bends.values(), *p.partial_controls])
        p.partial_controls = tuple(a for a in pool if a not in p.actions)[
            : len(p.original_controls)
        ]

    def repair(self, p, rows, safe, trials, left):
        if left < 2:
            return []
        ids = {rows[j].action: j for j in safe}
        x = p.boundary.state(p.plan_root)
        sides = (-1, 1) if sum(self.support.values()) < 0 else (1, -1)
        options = [
            f
            for f in dict.fromkeys(self.recovery_policies(left, sides))
            if f.action(p.guidance, x) in ids
        ]
        p.metrics["repairs"] += len(options)
        extra = []
        for t in self.forecast(p, options, "repair_calls"):
            if t.failed or (not t.hit and len(t.path) < t.policy.remaining):
                continue
            trial = Trial(
                ids[t.path[0]],
                left,
                "repair",
                path=t.path,
                state=p.boundary.state(t.handle),
                handle=t.handle,
                hit=t.hit,
                side=t.policy.side,
                clearance=t.gap,
            )
            self.repairs[id(trial)] = t.policy
            extra.append(trial)
        return extra

    def select_hit(self, p, hits, q, report):
        best = super().select_hit(p, hits, q, report)
        policy = report.get("policy")
        p.metrics["early_choice"] += int(bool(getattr(policy, "lead", 0)))
        p.metrics["bridge_choice"] += int(bool(getattr(policy, "reverse", 0)))
        return best

    def select_approach(self, p, trials, q, report):
        """Unverified progress can choose an action but never supplies a hit or a saved path."""

        def score(t):
            completed = not t.failed and len(t.path) == t.horizon
            progress = p.guidance.margin(t.state)
            return (
                completed,
                0 if completed else len(t.path),
                progress + 0.25 * t.clearance + p.review_weight * tanh(q(t.index)),
            )

        best = max(trials, key=score)
        p.metrics["approach_choice"] += 1
        p.metrics["incomplete_choice"] += int(not score(best)[0])
        return best


def guarded_recovery(left, sides):
    """Replace the medium-strength countersteer with a short, gentle departure."""
    for f in recovery(left, sides):
        if f.reverse and f.strength == 1.0:
            yield Departure(left, f.side, (3 * left + 15) // 16, strength=0.5)
        else:
            yield f


class GuardedPassage(DeadlinePassage):
    recovery_policies = staticmethod(guarded_recovery)

    def select_hit(self, p, hits, q, report):
        # Apply the same clearance preference as screening to measured hits.
        # If all are tight, preserve the normal ranking instead of dropping every route.
        roomy = [t for t in hits if t.clearance >= p.thresholds.gap]
        report["roomy_hits"] = len(roomy)
        return super().select_hit(p, roomy or hits, q, report)
