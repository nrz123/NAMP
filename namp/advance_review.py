"""Generate a physical alternative after the first backed-up joint sweep."""

from math import copysign

import numpy as np

from .adaptive_discovery import arrival_score
from .prefix_review import PrefixGraph, PrefixReview
from .rolling_recovery import Program


def as_program(f):
    if isinstance(f, Program):
        return f
    a = f.side * f.strength
    return Program(
        tuple(
            a if j < f.turning else -a if j < f.turning + f.reverse else 0.0
            for j in range(f.remaining)
        ),
        f.lead,
    )


def proposal(f, sign):
    # A finite change, followed by countersteering. The first control and
    # every later one must be evaluated on this policy's own physical state.
    base = as_program(f)
    duration = max(1, min(3, base.remaining // 5))

    def displacement(i):
        if i < duration:
            return 0.35 * sign
        if i < 2 * duration:
            return -0.22 * sign
        return 0.0

    return Program(
        tuple(max(-2.0, min(2.0, v + displacement(j))) for j, v in enumerate(base.lateral)),
        base.lead,
    )


def votes(center, side, values):
    """Select a finite proposal direction. No edge gives no vote."""
    default = 1 if side > center or (side == center and center <= 0) else -1
    if len(values) < 2:
        return default, default
    lo, hi = min(values, key=lambda x: x[1]), max(values, key=lambda x: x[1])
    if hi[1] - lo[1] < 0.15 or abs(hi[2] - lo[2]) < 0.01:
        return default, default
    return default, int(copysign(1, hi[2] - lo[2]))


def reserve(passes, controls, left, pending):
    # One new physical witness on each narrow sweep, one blend, and
    # an entire alternate maneuver. Allocation never relaxes the hard meter.
    return 2 + passes * (controls + 2) + left * int(pending)


class PairedGraph(PrefixGraph):
    def policy_weights(self, scores):
        w = super().policy_weights(scores)
        if self.iteration == 0:
            columns = [
                j
                for j, r in enumerate(self.rows[self.root])
                if r.action[0] == "prefix" and np.isfinite(scores[self.root, j])
            ]
            if len(columns) >= 2:
                w[self.root] *= 0.64
                w[self.root, columns] += 0.36 / len(columns)
        return w


class AdvanceReview(PrefixReview):
    coarse_model_type = PairedGraph
    guided = True
    narrow = False
    pending = False
    new_hits = ()

    def screen(self, p):
        d = super().screen(p)
        if d is not None or self.original != (1, 2, 1) or "discovery" not in p.audit:
            return d
        self.narrow = True
        self.pending = True
        env = p.boundary.env
        left = env.limit - env.steps
        rows = [
            r for r in p.audit["discovery"]["hits"] if r[1] >= 0.12 and (r[2] or r[3] >= 0.35)
        ]
        self.parent = max(rows, key=lambda r: arrival_score(left - r[2], r[1], r[3], left))[0]
        self.left = left
        self.log = p.audit["advance"] = dict(
            parent=self.parent, values=[], calls=0, mode="unavailable", hits=[]
        )
        return d

    def begin(self):
        super().begin()
        if self.narrow:
            # Compare two distinct endpoints before allocating a new control.
            # Later rounds reuse the original breadth at the coarse level.
            if self.pending:
                self.limits = (1, 1, 2)
            else:
                self.limits = (self.limits[0], 1, self.limits[2])

    def allowance(self, p):
        if not self.narrow:
            return super().allowance(p)
        future = max(0, p.c.value_iterations - len(self.reach))
        return self.remaining(p) - reserve(future, len(p.actions), self.left, self.pending)

    def representatives(self, p, source):
        rows = super().representatives(p, source)
        if not self.narrow or source != p.plan_root:
            return rows
        # The initial physical block remains available to the face sampler.
        # Only the root's conditional quadrature and diffusion are narrowed.
        heads = {self.samples_bank[i].path[0] for i, *_ in self.prefixes}
        heads.update(t.path[0] for t in self.samples_bank if t.hit and not t.failed)
        return [
            r
            for r in rows
            if not any(r.action) or r.action in heads or r.action not in p.actions
        ]

    def admission_order(self, p, graph, masses):
        ranked = super().admission_order(p, graph, masses)
        if not self.narrow or not self.pending:
            return ranked
        priority = {}
        origin = as_program(self.samples_bank[self.parent].policy).lateral[0]
        for i, _, _, pt in self.prefixes:
            a = as_program(self.samples_bank[i].policy).lateral[0]
            key = p.window.project(pt, tuple(graph.exp))
            priority[key] = max(
                priority.get(key, 0.0), 10.0 if i == self.parent else 1.0 + abs(a - origin)
            )
        return sorted(ranked, key=lambda pair: -priority.get(pair[0], 0.0))

    def propose_after_backup(self, p):
        if not self.pending:
            return
        self.pending = False
        graph = self.last
        if graph is None:
            return
        values = self.log["values"]
        for i, n, _, cell in self.prefixes:
            if i not in p.audit["access"][-1]:
                continue
            j = graph.point_ix[p.window.project(cell, tuple(graph.exp))]
            if graph.assigned(j):
                lateral = as_program(self.samples_bank[i].policy).lateral[0]
                values.append(
                    [
                        i,
                        lateral,
                        float(p.layer_decay**n * graph.read(j) - graph.read(graph.root)),
                    ]
                )
        env = p.boundary.env
        section = p.guidance.section(env.s, self.left)
        side = float(section[3]) if section else 0.0
        f = self.samples_bank[self.parent].policy
        default, guided = votes(as_program(f).lateral[0], side, values)
        sign = guided if self.guided else default
        self.log.update(side=side, default=default, guided=guided, sign=sign)
        plan = proposal(f, sign)
        remaining = p.remaining_calls(env)
        if remaining < reserve(p.c.value_iterations - 1, len(p.actions), self.left, True):
            self.log["mode"] = "reserve"
            return
        before = p.metrics["repair_calls"]
        trial = self.forecast(p, [plan], "repair_calls")[0]
        idx = len(self.samples_bank)
        self.samples_bank.append(trial)
        self.log.update(
            mode="tested",
            calls=p.metrics["repair_calls"] - before,
            steps=len(trial.path),
            failed=bool(trial.failed),
            index=idx,
        )
        if trial.hit and not trial.failed:
            m = float(p.guidance.margin(p.boundary.state(trial.handle)))
            self.new_hits = [[idx, float(trial.gap), self.left - len(trial.path), m]]
            self.log["hits"] = self.new_hits
            self.early = tuple(dict.fromkeys([*self.early, trial.path[0]]))

    def choose_ready(self, p, graph, step, passes, credits):
        if not self.narrow:
            return super().choose_ready(p, graph, step, passes, credits)
        # Keep the original discovery evidence separate and auditable.
        z = p.audit["discovery"]
        initial = z["hits"]
        try:
            z["hits"] = [*initial, *self.new_hits]
            d = super().choose_ready(p, graph, step, passes, credits)
        finally:
            z["hits"] = initial
        if d is not None:
            q = p.audit["ready"]
            self.log["selected"] = q["rows"][q["choice"]][0]
        return d


class GeometricReview(AdvanceReview):
    """Matched full NAMP control with only the new proposal direction masked."""

    guided = False
