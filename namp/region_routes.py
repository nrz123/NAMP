"""Use joint coarse backups to allocate a small number of feedback continuations."""

from dataclasses import dataclass
from math import sqrt

import numpy as np

from .continuity import Trial
from .deadline import Departure, GuardedPassage
from .entry import EntryField
from .joint_fast import JointReads, SparseFaces, SparseFine


class RouteView(JointReads):
    def write_layer(self, samples, p):
        samples = list(samples)
        super().write_layer(samples, p)
        if max(self.width) == 1:
            return
        for key, mass, _ in samples:
            if mass > 0 and self.anchor(key) is None:
                box = self.boxes(key)[0]
                self.field.hints[box] = self.field.banks[0].records[box]


class RouteField(EntryField):
    view_type = RouteView

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hints = {}


@dataclass(frozen=True)
class Launch:
    """One already scored action followed by state feedback."""

    first: tuple
    tail: Departure

    @property
    def remaining(self):
        return 1 + self.tail.remaining

    @property
    def side(self):
        return self.tail.side

    @property
    def lead(self):
        return self.tail.lead

    def advance(self):
        return self.tail

    def action(self, guidance, state, index=0):
        return self.tail.action(guidance, state, index - 1) if index else self.first

    def tolist(self):
        return [list(self.first), self.tail.tolist()]


def shortlist(states, h, progress, sides, boxes, values, guided):
    """Match two-step states to boxes in fine-grid units. Reserve both turn signs."""
    if not len(states) or not boxes:
        return []
    x = np.asarray(states)[:, None, :]
    lo = np.array([b.lo for b in boxes])
    hi = np.array([b.hi for b in boxes])
    distance = np.linalg.norm(np.maximum(0, np.maximum(lo - x, x - hi)) / h, axis=2)
    q = np.asarray(values)
    bonus = np.tanh((q - np.median(q)) / max(0.03, float(q.std())))
    match = -distance + (0.9 if guided else 0.0) * bonus
    match[distance > 3] = -np.inf
    targets = match.argmax(axis=1)
    merit = match.max(axis=1) + 0.25 * np.asarray(progress)
    chosen = []
    for side in (-1, 1):
        ids = [i for i, s in enumerate(sides) if s == side and np.isfinite(merit[i])]
        for i in sorted(ids, key=lambda i: -merit[i])[:2]:
            chosen.append((i, int(targets[i])))
    return chosen


class RoutePassage(GuardedPassage):
    model_type = SparseFine
    coarse_model_type = SparseFaces

    def __init__(self):
        super().__init__()
        self.new_routes = {}

    def screen(self, p):
        p.regions.hints.clear()
        p.route_log = None
        return super().screen(p)

    def repair(self, p, rows, safe, trials, left):
        extra = super().repair(p, rows, safe, trials, left)
        sim = p.boundary
        x = sim.env.feat(sim.state(p.plan_root))
        boxes = [b for b in p.regions.hints if not b.contains(x)]
        if not boxes or left < 4 or not safe:
            return extra
        ids = {rows[j].action: j for j in safe}
        # Even with no cache hits this cannot displace the ordinary verification.
        if p.remaining_calls(sim.env) < 4 * len(ids) + 4 * (left - 2):
            return extra
        risk = p.c.risk_weight
        values = [v.value - risk * sqrt(v.variance) for v in map(p.regions.hints.get, boxes)]
        options = [
            Launch(a, Departure(left - 1, s, (3 * left + 7) // 8 - 1, min(2, left // 6), 0.72))
            for a in ids
            for s in (-1, 1)
        ]
        before = p.metrics["repair_calls"]
        prefix = self.forecast(p, options, "repair_calls", depth=2)
        live = [t for t in prefix if len(t.path) == 2 and not t.failed and not t.hit]
        states = [sim.state(t.handle) for t in live]
        picks = shortlist(
            [sim.env.feat(s) for s in states],
            p.h,
            [p.guidance.margin(s) for s in states],
            [t.policy.side for t in live],
            boxes,
            values,
            p.region_guidance,
        )
        log = p.route_log = dict(
            pool=(tuple(ids), boxes, values, [t.path for t in live]),
            offered=len(options),
            live=len(live),
            targets=len(boxes),
            selected=[],
            adopted=-1,
        )
        complete = self.forecast(p, [live[i].policy for i, _ in picks], "repair_calls")
        for slot, ((i, k), t) in enumerate(zip(picks, complete, strict=True)):
            # Audit only safe physical endpoints. No credit for the initial condition.
            path = []
            handle = p.plan_root
            for action in t.path:
                handle = self.targets[handle, action]
                path.append(sim.env.feat(sim.state(handle)))
            log["selected"].append((i, k, values[k], t.hit, boxes[k], path))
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
            self.new_routes[id(trial)] = slot
            extra.append(trial)
        log["cost"] = p.metrics["repair_calls"] - before
        return extra

    def select_hit(self, p, hits, q, report):
        best = super().select_hit(p, hits, q, report)
        if id(best) in self.new_routes:
            p.route_log["adopted"] = self.new_routes[id(best)]
        return best
