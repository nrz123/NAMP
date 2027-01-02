"""Conditional successor distributions for the fine graph only.

Keep the exact nominal ledger separate for certification of continuous paths.
"""

from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from .focused import FocusedFine
from .graph import DEAD, discounted_coefficients, effective_law, event_of
from .interface import LimitedLayers
from .joint_fast import RowValues
from .sampling import label
from .soft_policy import MixedModel


class ChanceFine(RowValues, LimitedLayers, MixedModel):
    # Use the general second-moment operator, including between-branch spread.
    policy_weights = FocusedFine.policy_weights


def integrate(p, row, handles, weights):
    sim = p.boundary
    origin = sim.point(p.plan_root)
    raw = Counter()
    witnesses = defaultdict(Counter)
    for h, w in zip(handles, weights, strict=True):
        edge = (
            label(p, origin, h) if p.window.contains(sim.env.feat(sim.state(h))) else (DEAD, 1)
        )
        raw[edge] += w
        if event_of(edge[0]) is None:
            witnesses[edge][h] += w
    law = effective_law(raw, p.c.prune)
    front = {edge: dict(w) for edge, w in witnesses.items() if edge in law}
    # Quadrature nodes are not independent measurements. Keep one physical
    # observation and do not invent a separate validation sample.
    return replace(
        row,
        prob=law,
        coefficient=discounted_coefficients(law, p.layer_decay),
        front=front,
        raw=dict(raw),
        validation=law,
        raw_validation=dict(raw),
    )


class ConditionalRoot:
    model_type = ChanceFine

    def __init__(self):
        super().__init__()
        self.conditional = {}

    def conditional_controls(self, p, controls):
        sim = p.boundary
        if sim.env.limit - sim.env.steps < 2:
            return controls
        fresh = [r for r in controls if r.action not in self.conditional]
        if fresh:
            kicks, weights = p.guidance.quadrature()
            log = p.audit.setdefault("innovation", dict(rows=0, split=0, branches=0))
            pending = []
            for r in fresh:
                h = self.targets[p.plan_root, r.action]
                # Terminal labels depend on position and attitude only.
                if sim.event(h):
                    self.conditional[r.action] = r
                    continue
                if r.rewards:
                    raise ValueError("conditional root requires terminal-only flight rewards")
                states = np.repeat(sim.state(h)[None], len(kicks), axis=0)
                p.guidance.kick(states, kicks)
                pending.append((r, [sim.register(x) for x in states]))
            sim.prepare_points([h for _, hs in pending for h in hs])
            for r, hs in pending:
                new = integrate(p, r, hs, weights)
                self.conditional[r.action] = new
                log["rows"] += 1
                log["split"] += int(len(new.prob) > 1)
                log["branches"] += len(new.prob)
        return [self.conditional[r.action] for r in controls]

    def model(self, p, groups, rows, exp, points, source_exp=None, root_index=0):
        if source_exp is None and groups[root_index][0] == p.plan_root:
            rows = rows.copy()
            rows[root_index] = self.conditional_controls(p, rows[root_index])
        return super().model(p, groups, rows, exp, points, source_exp, root_index)
