"""One-step entry-conditioned coarse transitions from already measured paths."""

import numpy as np

from .fixed_grid import JointView
from .graph import DEAD, event_of
from .interface import LIVE, action_row
from .refinement import AdaptivePassage, PhysicalField


class EntryView(JointView):
    def _anchor_value(self, point):
        value = super()._anchor_value(point)
        if value == 1 and not self.field.whole_goal(*self.bounds(point)):
            # An overlap still has its distance prior. It cannot end a chain.
            return None
        return value


class EntryField(PhysicalField):
    view_type = EntryView


def exits(paths, events, lower, upper, origin, radii, *, timing=None):
    """First exit from the joint box for each control, before a stop.

    Only credit a passage with positive duration and a unique face.
    The same control must traverse both interfaces. An unresolved
    crossing never casts a negative vote on another face. Optional timing
    records use continuous substep units. A still-open interval ends in None.
    """
    starts, ends = paths[:, :-1], paths[:, 1:]
    delta = ends - starts
    flat = delta == 0
    outside = np.any(flat & ((starts < lower) | (starts >= upper)), axis=2)
    scale = np.where(flat, 1.0, delta)
    a, b = (lower - starts) / scale, (upper - starts) / scale
    entry = np.maximum(0, np.where(flat, -np.inf, np.minimum(a, b)).max(axis=2))
    bounds = np.where(flat, np.inf, np.maximum(a, b))
    leave = bounds.min(axis=2)
    stop = (events != 0) | np.any(abs(ends - origin) > radii, axis=2)
    valid = ~np.logical_or.accumulate(stop, axis=1)
    occupied = ~outside & (np.minimum(leave, 1.0) > entry)
    # A stop in the current segment is ambiguous. A later stop cannot
    # invalidate a crossing completed in an earlier physical substep.
    possible = occupied.copy()
    possible[:, 1:] &= valid[:, :-1]
    result = set()
    touched = possible.any(axis=1)
    # A trajectory ending exactly on the inclusive boundary can be a
    # valid landing without occupying a positive-duration interval.
    landed = np.all((ends[:, -1] >= lower) & (ends[:, -1] < upper), axis=1)
    unresolved = bool(np.any(~touched & valid[:, -1] & landed))
    for i in np.flatnonzero(touched):
        j = int(possible[i].argmax())
        if timing is not None:
            start = float(j + entry[i, j])
        while valid[i, j] and leave[i, j] > 1 and j + 1 < leave.shape[1]:
            j += 1
        if not valid[i, j] or not occupied[i, j] or leave[i, j] >= 1:
            if (
                timing is not None
                and j == leave.shape[1] - 1
                and valid[i, j]
                and occupied[i, j]
                and leave[i, j] > 1
                and landed[i]
            ):
                timing.append((i, start, None, None))
            unresolved = True
            continue
        axes = np.flatnonzero(abs(bounds[i, j] - leave[i, j]) <= 1e-12)
        if len(axes) != 1:
            unresolved = True
            continue
        k = int(axes[0])
        face = (k, 1 if delta[i, j, k] > 0 else -1)
        result.add(face)
        if timing is not None:
            timing.append((i, start, float(j + leave[i, j]), face))
    return frozenset(result), unresolved


def adjust(row, evidence, decay):
    """Pool at most one incoming vote with the original n-of-m face law."""
    if row.action[0] != "face":
        return row
    _, axis, sign, n, m = row.action
    live = [k for k in row.prob if event_of(k[0]) is None]
    if len(live) != 1 or any(k != live[0] and k != (DEAD, 1) for k in row.prob):
        return row
    yes = no = 0.0
    for share, directions, unresolved in evidence:
        if (axis, sign) in directions:
            yes += share
        elif directions and not unresolved:
            no += share
    if not (yes or no):
        return row
    probability = (n + yes) / (m + yes + no)
    if abs(probability - n / m) < 1e-12:
        return row
    # Keep raw n,m on the action for auditing. SingleWeightFaces reads
    # the law, never the counts, for both forward and reverse propagation.
    law = {live[0]: probability, (DEAD, 1): 1 - probability}
    return action_row(row.action, law, decay, samples=m)


class EntryPassage(AdaptivePassage):
    def __init__(self):
        super().__init__()
        self.sources = {}
        self.routes = {}

    def allowance(self, planner):
        extra = len(planner.partial_controls)
        left = planner.boundary.env.limit - planner.boundary.env.steps
        return super().allowance(planner) - extra * min(
            planner.review_horizon, planner.c.depth, left
        )

    def refine_root(self, planner, graph, scores, risk):
        from .weighted import rescore_root

        rows = graph.rows[graph.root]
        old = {r.action for r in rows}
        new = [a for a in planner.partial_controls if a not in old]
        sim = planner.boundary
        if (
            not new
            or planner.remaining_calls(sim.env) < len(new)
            or any(sim.event(planner.root_predictions[a]) > 0 for a in old)
        ):
            return graph, scores, risk
        root = planner.plan_root
        self.predict(planner, root, new)
        planner.metrics["partial_controls"] += len(new)
        return rescore_root(planner, graph, rows + [self.row(planner, root, a) for a in new])

    def sample_faces(self, planner, point, exp, faces):
        rows = super().sample_faces(planner, point, exp, faces)
        # Keep the original paired draws only. Extra controls were
        # requested selectively and would bias this second-stage sample.
        for _, _, dest, draws, votes in self.checked:
            cells = tuple(c for c, v in zip(draws, votes, strict=True) if v == LIVE)
            if cells:
                self.sources[point, dest, exp] = cells
        return rows

    def entry_paths(self, key, cell):
        return self.probes[cell]

    def routes_from(self, planner, source, point, exp):
        key = source, point, exp
        if key not in self.routes:
            cells = self.sources.get(key, ())
            routes = []
            if cells:
                lo, hi = planner.regions.view(exp).bounds(point)
                w = planner.window
                for cell in cells:
                    directions, unknown = exits(
                        *self.entry_paths(key, cell), lo, hi, w.origin, w.rules.radii
                    )
                    routes.append((directions, unknown))
                    planner.metrics["entry_draws"] += 1
                    planner.metrics["known_exits"] += int(bool(directions))
            self.routes[key] = routes
        return self.routes[key]

    def admitted_rows(self, planner, graph, edges, point, exp):
        # The local sample cache is independent of the preceding frontier.
        # A conditioned row belongs only to this graph and this admission.
        rows = self.rows_at(planner, point, exp)
        if rows[0].action[0] != "face":
            return rows
        evidence = self.incoming(planner, graph, edges, point, exp)
        return self.condition(planner, rows, evidence)

    def incoming(self, planner, graph, edges, point, exp):
        column = edges.targets.index(("unknown", point))
        total = edges.mass[column]
        evidence = []
        for j in np.flatnonzero(edges.col == column):
            if edges.data[j] <= 0:
                continue
            source = graph.points[edges.nodes[edges.source[j]]]
            routes = self.routes_from(planner, source, point, exp)
            if routes:
                share = float(edges.data[j] / total) / len(routes)
                evidence.extend((share, faces, unknown) for faces, unknown in routes)
        return evidence

    def condition(self, planner, rows, evidence):
        if not evidence:
            return rows
        revised = []
        for row in rows:
            new = adjust(row, evidence, planner.layer_decay)
            revised.append(new)
            if new is not row:
                key = (
                    "entry_down"
                    if new.prob.get((DEAD, 1), 0) > row.prob.get((DEAD, 1), 0)
                    else "entry_up"
                )
                planner.metrics[key] += 1
        return revised
