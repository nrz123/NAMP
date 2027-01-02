"""R243. Reserve time for recovery and distinguish warnings from imminent danger."""

from .deadline import Departure
from .early_review import IncrementalReview
from .planner import Decision


def exposure(clearance, margin, spare, left):
    """Dimensionless soft costs. A deeply reached goal needs less time in reserve."""
    risk = max(0.0, 1.0 - clearance / 0.30)
    pressure = max(0, 2 - spare) / 2 * min(1.0, (6 / left) ** 2)
    late = pressure * (1.0 - 0.5 * min(1.0, max(0.0, margin)))
    return 0.08 * risk + 0.16 * late


def corrections(left):
    lead = min(2, max(1, left // 6))
    yield Departure(left, lead=lead)
    for sign in (-1, 1):
        for strength in (0.50, 1.0):
            yield Departure(left, sign, max(1, (left + 3) // 5), lead, strength)


class TimedReview(IncrementalReview):
    def rank_hits(self, p, hits, score):
        env = p.boundary.env
        left = env.limit - env.steps
        values = [float(score(t)) for t in hits]
        rows = [
            (v, float(t.clearance), float(p.guidance.margin(t.state)), left - len(t.path))
            for t, v in zip(hits, values, strict=True)
        ]
        ranking = [v - exposure(g, m, s, left) for v, g, m, s in rows]
        old = max(range(len(rows)), key=values.__getitem__)
        new = max(range(len(rows)), key=ranking.__getitem__)
        # Only the first pool precedes the incumbent veto and common-wind review.
        if "timing" not in p.audit:
            p.audit["timing"] = dict(
                rows=rows, old=old, new=new, changed=hits[old].path[0] != hits[new].path[0]
            )
        return hits[new]

    def choose_local(self, p, trials, scores, log):
        return max(scores, key=scores.get)

    def screen(self, p):
        last = p.last_warning
        tight_before = p.metrics["tight"]
        decision = super().screen(p)
        if decision is not None:
            return decision
        env = p.boundary.env
        left = min(p.c.depth, env.limit - env.steps)
        preview = p.audit.get("preview")
        reason = "warning"
        # Counter totals span the flight. Classify a rejected screen by its delta.
        if self.alert is None:
            reason = "tight" if p.metrics["tight"] > tight_before else "no_hit"
        if left < 4 or env.steps - p.last_patch < 3 or p.guidance.urgent(env.s):
            return None
        if self.alert is not None:
            if preview["at"] <= 3 or preview["gap"] is None:
                return None
            # The worst margin can be late even when a nearer point is unsafe.
            h = p.plan_root
            near = []
            for i in range(3):
                a = self.alert.action(p.guidance, p.boundary.state(h), i)
                h = self.targets[h, a]
                near.append(p.boundary.state(h))
            if p.guidance.risk(near, p.expected, env.s)[0] <= 0:
                return None
        elif not p.feedback or not p.metrics["full"]:
            # Do not replace initial multiscale discovery with a local controller.
            return None
        opts = list(corrections(left))
        if p.remaining_calls(env) < left * len(opts):
            return None
        before = p.metrics["screen_calls"]
        trials = self.forecast(p, opts, "screen_calls")
        log = p.audit["local"] = dict(
            reason=reason,
            calls=p.metrics["screen_calls"] - before,
            accepted=-1,
            routes=[],
            decay=p.layer_decay,
        )
        scores = {}
        for j, t in enumerate(trials):
            if t.failed or not t.hit:
                continue
            h = p.plan_root
            states = []
            for a in t.path[:5]:
                h = self.targets[h, a]
                states.append(p.boundary.state(h))
            slack = 1.0
            if len(states) >= 2 and p.guidance.posts:
                slack = p.guidance.risk(states, p.expected, env.s)[0]
            spare = left - len(t.path)
            margin = float(p.guidance.margin(p.boundary.state(t.handle)))
            log["routes"].append([j, float(t.gap), margin, spare, slack, t.path[0]])
            if t.gap < p.thresholds.gap or slack <= 0 or (not spare and margin < 0.35):
                continue
            scores[j] = (
                p.layer_decay ** len(t.path) * (0.8 + 0.2 * margin)
                + 0.30 * t.gap
                - exposure(t.gap, margin, spare, left)
            )
        if not scores:
            return None
        j = self.choose_local(p, trials, scores, log)
        if j is None:
            return None
        log["accepted"] = j
        t = trials[j]
        action = t.path[0]
        if self.alert is None:
            p.metrics[reason] -= 1
        else:
            # Local intervention does not start the full-search cooldown.
            p.last_warning = last
        p.last_patch = env.steps
        p.metrics["screen_hits"] += 1
        p.metrics["proposed"] += 1
        p.metrics["early_choice"] += int(bool(t.policy.lead))
        data = dict(
            policy=t.policy, age=0, gap=t.gap, depth=len(t.path), hit=True, mode="proposed"
        )
        expected = p.boundary.state(p.root_predictions[action]).copy()
        return Decision(
            p.plan_root, env.steps, action, [], [], [], dict(screen=data, expected=expected)
        )
