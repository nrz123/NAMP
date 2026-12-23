"""Recursive, geometry-defined abstract actions for the direct regional planner.

The decision owns the physical cache. Each new value pass owns a fresh hierarchy
of child laws. Frontier membership is never the set of children of a point.
"""

from itertools import product

import numpy as np

from .abstraction import Projection, _abstract_row, _direct_group
from .coordinates import exponent, integer_vector, shift
from .diffusion import diffuse
from .graph import DEAD, FAIL, GOAL, LawRow, LawView, event_of
from .inheritance import next_offset
from .soft_policy import MixedModel, SoftPolicy, SoftUpdates, combine


def children(point, old, new, grid=None):
    """Exact inverse of one adjacent projection, including clipped end bins."""
    point = integer_vector(point)
    old = exponent(old, len(point))
    new = exponent(new, len(point))
    if old == new or any(a > b for a, b in zip(old, new)):
        raise ValueError("expected a strictly coarser grid")
    lower = grid.ranges(old) if grid else {}
    upper = grid.ranges(new) if grid else {}
    axes = []
    for i, (k, a, b) in enumerate(zip(point, old, new)):
        size = 1 << (b - a)
        start = k * size - size // 2
        end = start + size
        if i not in lower:
            axes.append(range(start, end))
            continue
        lo, hi = lower[i]
        left, right = upper[i]
        if not left <= k <= right:
            raise ValueError("parent outside finite grid")
        if left == right:
            axes.append(range(lo, hi + 1))
        elif i in grid.periodic:
            if not grid.moving:
                start = k * size
            axes.append(tuple(j % (hi + 1) for j in range(start, start + size)))
        else:
            # Grid.project clamps out-of-range indices into the two edge cells.
            axes.append(
                range(
                    lo if k == left else max(lo, start),
                    hi + 1 if k == right else min(hi + 1, end),
                )
            )
    widths = tuple(1 << n for n in old)
    for child in product(*axes):
        if grid and grid.domain.disks:
            center = tuple(x * h for x, h in zip(child, widths))
            if not grid.box(center, widths).volume:
                continue
        yield child


def _center_handle(sim, point):
    """Recover one canonical physical representative, even for off-chain leaves."""
    if sim.grid is None:
        local = point
    else:
        grid = sim.grid
        box = grid.box(point, (1,) * len(point))
        if not box.volume:
            raise ValueError("empty fine cell")
        # Truncated boundary cells and periodic charts can have displaced centers.
        local = sim.frame.local(grid.domain.wrap(box.mid))
    handle = sim.realize(local)
    if handle is None or sim.point(handle) != point:
        raise ValueError(f"cannot realize center of fine cell {point}")
    return handle


def _terminal(event):
    law = {(event, 1): 1.0}
    return LawRow(0, law, law, frozenset())


def _mixture(planner, exp, point, rows):
    """Evaluate sparse Q from the same regional field for every source cell."""
    if all(row.stopped for row in rows):
        return _terminal(DEAD)
    view = planner.regions.view(exp)
    active = planner.increment.graphs.get(exp)
    scores = np.full(len(rows), -np.inf)
    for i, row in enumerate(rows):
        if row.stopped:
            continue
        q = -row.cost + sum(v for edge, v in row.rewards.items() if edge in row.prob)
        for label, coefficient in row.coefficient.items():
            event = event_of(label)
            if event is None:
                target = shift(point, label[1])
                # The same stopped-cell boundary as the active graph, also
                # when a successor is queried from outside the frontier.
                j = None if active is None else active.point_ix.get(target)
                value = active.read(j) if j is not None else view.get(target, 0.0)
                q += coefficient * value
            elif event == GOAL:
                q += coefficient
            elif event == FAIL:
                q -= coefficient
        scores[i] = q
    updates = planner.increment
    weights = planner.soft_policy.weights(scores[None, :], updates.iteration)[0]
    mixed = combine(rows, weights, planner.layer_decay)
    # Propagate the effective law, including all stopped mass. No hidden
    # normalization and no resurrection of pruned edges at a higher scale.
    rewards = {k: v for k, v in mixed.rewards.items() if k in mixed.prob}
    return LawRow(
        int(weights.argmax()),
        mixed.prob,
        mixed.prob,
        frozenset(mixed.anchors),
        rewards=rewards,
        samples=mixed.samples,
    )


class ValueModel(MixedModel):
    value_only = True


class RecursiveUpdates(SoftUpdates):
    """Build full sibling groups on demand. Never average across source cells."""

    coarse_model_type = ValueModel

    def begin(self):
        super().begin()
        self.finer_exp = {}
        self.groups = {}
        self.laws = {}

    def law(self, planner, exp, point):
        key = exp, point
        if key in self.laws:
            planner.metrics["child_law_hits"] += 1
            return self.laws[key]
        view = planner.regions.view(exp)
        anchor = view.anchor(point)
        if anchor is not None:
            result = _terminal(GOAL if anchor > 0 else FAIL)
        else:
            if exp == planner.fine_exp:
                sim = planner.boundary
                handle = _center_handle(sim, point)
                rows = self.representatives(planner, handle)
                planner.metrics["geometry_leaves"] += 1
                if exp not in self.graphs or point not in self.graphs[exp].point_ix:
                    planner.metrics["off_chain_leaves"] += 1
            else:
                _, rows = self.actions(planner, exp, point)
            result = _mixture(planner, exp, point, rows)
        self.laws[key] = result
        return result

    def actions(self, planner, exp, point):
        key = exp, point
        if key in self.groups:
            planner.metrics["geometry_group_hits"] += 1
            return self.groups[key]
        old = self.finer_exp[exp]
        points, laws = [], []
        for child in children(point, old, exp, self.grid):
            points.append(child)
            laws.append(self.law(planner, old, child))
        if not points:
            raise ValueError(f"no valid children for {exp}, {point}")
        # A local LawView has exactly one bucket. Each row uses its own
        # starting phase to project its destinations onto the parent grid.
        source = LawView(old, tuple(points), tuple(laws), 0)
        projection = self.projection(source, exp)
        if set(projection.buckets) != {point}:
            raise ArithmeticError("child assignment disagrees with forward projection")
        rows = _direct_group(
            planner, projection, projection.buckets[point], remove_stopped=True
        )
        for row in rows:
            # Projection indices refer to the original, unfiltered child list.
            row.action = ("abstract", points[row.action[1]])
        planner.metrics["geometry_groups"] += 1
        planner.metrics["geometry_sources"] += len(points)
        planner.metrics["removed_self_loops"] += len(points) - len(rows)
        planner.metrics["partial_self_loops"] += sum(DEAD in row.coefficient for row in rows)
        planner.metrics["stopped_groups"] += int(not rows)
        planner.metrics["geometry_actions"] += len(rows)
        # Publish a parent only after all children have finished successfully.
        self.groups[key] = tuple(points), rows
        return self.groups[key]

    def partition_model(self, planner, lower, exp):
        # Deferred caching lasts until this decision is executed or interrupted.
        self.coarse_started = True
        old = tuple(map(int, lower.exp))
        self.finer_exp[exp] = old
        # Only the original allowance for *extra coarse nodes* depends on
        # the projected footprint. No row or child is selected from its buckets.
        footprint = Projection(lower, exp, self.grid)
        origin = footprint.mapped[lower.root]
        extra = planner.c.interp_budget
        points, groups, rows = [], [], []
        view = planner.regions.view(exp)
        point = origin
        while True:
            fixed = view.anchor(point)
            if fixed is not None:
                # A root already covered by an anchor needs no physical queries.
                law = {(GOAL if fixed > 0 else FAIL, 1): 1.0}
                group = ()
                choices = [
                    _abstract_row(planner, law, law, ("absorbed", point), inferred=False)
                ]
            else:
                _, choices = self.actions(planner, exp, point)
                group = tuple(row.action[1] for row in choices)
                if not choices:
                    # The graph needs one structural row for a terminal point.
                    # No geometric child is assigned its weight or its identity.
                    law = {(DEAD, 1): 1.0}
                    choices = [
                        _abstract_row(planner, law, law, ("stopped", point), inferred=False)
                    ]
            points.append(point)
            groups.append(group)
            rows.append(choices)
            graph = self.model(
                planner, groups.copy(), rows.copy(), exp, points.copy(), source_exp=old
            )
            graph.offset = next_offset(lower.offset or planner.fine_exp, old, exp)
            graph.lower_selected_rows = tuple(row.row_id for row in lower.rows)
            planner.attach_values(graph)
            chain = diffuse(planner, graph)
            outside = [
                (v, k[1])
                for k, v in chain["events"].items()
                if k[0] == "unknown" and v > 0 and (extra > 0 or k[1] in footprint.buckets)
            ]
            if not outside or len(points) >= planner.c.budget_cap:
                break
            # Only the admission order depends on probability. The source set
            # of the new point is exactly the same geometric rule as the root.
            point = max(outside, key=lambda item: item[0])[1]
            if point not in footprint.buckets:
                extra -= 1
                planner.metrics["recursive_extra"] += 1
            planner.metrics["recursive_frontier"] += 1
        planner.metrics["abstract_models_built"] += 1
        planner.metrics["abstract_rows_built"] += sum(map(len, graph.rows))
        planner.metrics["independent_abstract_actions"] += sum(map(len, groups))
        return graph


def use_recursive_actions(
    planner, temperature=0.06, *, translation_axes=(), translation_scope="all"
):
    """Enable the full geometric action set on an existing direct regional planner."""
    if planner.engine != "direct" or planner.action_blend is None:
        raise ValueError("recursive actions require the direct regional blend controller")
    if translation_scope not in ("all", "coarse"):
        raise ValueError("translation scope must be 'all' or 'coarse'")
    planner.translation_axes = planner.boundary.validate_translation(translation_axes)
    planner.translation_scope = translation_scope
    planner.direct_interpolation = False
    planner.filter_self_loops = True
    planner.soft_policy = SoftPolicy(temperature=temperature)
    planner.updates_factory = RecursiveUpdates
    return planner
