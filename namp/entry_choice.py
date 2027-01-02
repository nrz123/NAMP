"""Correct a distant target score using pre-existing physical routes."""

import numpy as np

from .distant_routes import DistantPassage, destination_scores

RULES = ("fixed", "support", "reach", "gate")


def choose(rule, scores, footprints, total, conditional, n):
    if rule not in RULES:
        raise ValueError(rule)
    first = int(np.argmax(scores))
    same = np.array([k == footprints[first] for k in footprints])
    adjusted = scores + 0.65 * total / max(1, n)
    if rule != "support":
        adjusted = adjusted + 0.65 * (conditional - 0.5)
    if rule == "fixed":
        adjusted = np.where(same, adjusted, -np.inf)
    chosen = int(np.argmax(adjusted))
    skip = rule == "gate" and (total[chosen] < 1 or conditional[chosen] < 0.25)
    return first, chosen, bool(skip)


class EntryChoice(DistantPassage):
    def __init__(self):
        super().__init__()
        self.observed = {}
        self.closed = False

    def forecast(self, p, policies, phase, depth=None):
        rows = super().forecast(p, policies, phase, depth)
        if not self.closed and depth is None:
            for t in rows:
                if len(t.path) >= 3:
                    self.observed[tuple(t.path)] = None
        return rows

    def samples(self, p):
        sim = p.boundary
        for controls in self.observed:
            h = p.plan_root
            path = []
            for i, a in enumerate(controls, 1):
                h = self.targets[h, a]
                if i >= 3:
                    path.append(sim.env.feat(sim.state(h)))
            yield np.asarray(path)

    def lock(self, p, candidates):
        self.closed = True
        if not candidates:
            return None
        boxes = [b for b, _, _ in candidates]
        base, q = destination_scores(candidates, p.regions.hints, True, p.c.risk_weight)
        paths = list(self.samples(p))
        total, conditional = p.guidance.entry_support(paths, boxes, p.h)
        footprints = [p.guidance.footprint(b) for b in boxes]
        old, new, skip = choose(p.entry_rule, base, footprints, total, conditional, len(paths))
        alt = {
            p.guidance.speeds(b)
            for b, k in zip(boxes, footprints, strict=True)
            if k == footprints[old]
        }

        def detail(i):
            return [i, float(base[i]), float(total[i]), float(conditional[i])]

        p.audit["entry"] = dict(
            paths=len(paths),
            siblings=len(alt),
            initial=detail(old),
            selected=detail(new),
            same_place=footprints[new] == footprints[old],
            same_speed=p.guidance.speeds(boxes[new]) == p.guidance.speeds(boxes[old]),
            skipped=skip,
        )
        if skip:
            return None
        return boxes[new], candidates[new][1], float(q[new])
