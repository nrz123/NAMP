"""R183. Update a graph within one value iteration. No persistent planning results."""

import math
from collections import defaultdict
from copy import copy
from dataclasses import replace

import numpy as np

from .abstraction import Projection
from .coordinates import integer_vector, shift
from .diffusion import ForwardChain
from .graph import DEAD, Model, event_of
from .planner import Planner


class IncrementalPlanner(Planner):
    def plan(self, *, alternative_level=None):
        self.increment = getattr(self, "updates_factory", Updates)()
        try:
            return super().plan(alternative_level=alternative_level)
        finally:
            del self.increment


class CachedProjection(Projection):
    """The end point of a delta depends on the source phase and both scales."""

    def __init__(self, lower, scale, labels, grid=None):
        super().__init__(lower, scale, grid)
        self.labels = labels

    def label(self, index, label):
        key = self.lower.points[index], label
        if key not in self.labels:
            self.labels[key] = super().label(index, label)
        return self.labels[key]


class Updates:
    def __init__(self):
        self.labels = defaultdict(dict)
        self.direct = {}
        self.graphs = {}

    def begin(self):
        # Even with identical geometry, hints and exploration bonuses may change.
        self.graphs.clear()

    def projection(self, lower, scale):
        return CachedProjection(
            lower,
            scale,
            self.labels[tuple(lower.exp), tuple(scale)],
            getattr(self, "grid", None),
        )

    def bucket(self, planner, projection, children, build):
        # Include ordered laws and evidence. Support couples all rows in a bucket.
        lower = projection.lower
        keys = []
        for i in children:
            r = lower.rows[i]
            keys.append(
                (
                    i,
                    lower.points[i],
                    r.row_id,
                    tuple(r.prob.items()),
                    tuple(r.validation.items()),
                    r.anchors,
                    r.inferred,
                    tuple(r.rewards.items()),
                    r.samples,
                )
            )
        key = tuple(lower.exp), tuple(projection.scale), tuple(keys)
        if key not in self.direct:
            self.direct[key] = build(planner, projection, children)
            return self.direct[key]
        planner.metrics["projected_rows_reused"] += len(children)
        choices = []
        for i, row in zip(children, self.direct[key], strict=True):
            # A newly covered destination may suppress a request even when its law is unchanged.
            front = projection.route(i, row.law)
            choices.append(row if front == row.front else replace(row, front=front))
        return choices

    def model(self, planner, groups, rows, exp, points, source_exp=None, root_index=0):
        key = tuple(exp)
        if key not in self.graphs:
            model_type = getattr(self, "model_type", DynamicModel)
            if source_exp is not None:
                model_type = getattr(self, "coarse_model_type", model_type)
            self.graphs[key] = model_type(
                groups, [r.copy() for r in rows], exp, points, source_exp, root_index
            )
        else:
            g = self.graphs[key]
            if g.root != root_index or g.source_exp != source_exp:
                raise ValueError("inconsistent path within one iteration")
            g.patch(planner, groups, [r.copy() for r in rows], points)
        return self.graphs[key]


def checkpoint(chain):
    """Layer mass dictionaries are immutable after advance. Counters and sets are not."""
    state = copy(chain)
    for name in ("layers", "arrivals", "events", "front", "anchors", "seen_unknown"):
        setattr(state, name, getattr(chain, name).copy())
    return state


class DynamicModel(Model):
    def __init__(self, *args):
        self.targets = {}
        self.products = {}
        self.reused = 0
        self.dirty = set()
        self.snapshots = []
        self.previous = ()
        self.refresh = None
        super().__init__(*args)

    def destination(self, i, label):
        key = self.points[i], label[1]
        if key not in self.targets:
            self.targets[key] = shift(*key)
        return self.targets[key]

    def resolve(self, i, lab):
        event = event_of(lab)
        if event is not None:
            return event
        target = self.destination(i, lab)
        j = self.point_ix.get(target)
        return ("unknown", target) if j is None else ("known", j)

    def refresh_bonus(self, beta, visits):
        for i, j in self.refresh:
            self.bonus[i, j] = 0
            for (label, _), mass in self.rows[i][j].prob.items():
                if event_of(label) is not None or not any(label[1]):
                    continue
                target = self.destination(i, label)
                if hasattr(self, "regions") and self.regions.anchor(target) is not None:
                    continue
                dst = self.point_ix.get(target)
                if dst is None or not self.dead(dst):
                    self.bonus[i, j] += beta * mass / math.sqrt(1 + visits[target])

    def patch(self, planner, groups, rows, points):
        """Keep the stable block. Rebind incoming edges when a target enters/leaves.

        Direct coarse sources precede interpolation. After fine growth the old
        interpolated suffix can disappear or move, so never assume its indices
        survive. Re-evaluate the original interpolation priority in that case.
        """
        old = self.rows
        n = len(points)
        width = max(map(len, rows))
        keep = min(n, self.n)
        for i in range(keep):
            if points[i] != self.points[i]:
                keep = i
                break
        pts = self.points[:keep] + [integer_vector(p, len(self.exp)) for p in points[keep:]]
        new_ix = {p: i for i, p in enumerate(pts)}
        if len(new_ix) != n:
            raise ValueError("duplicate lattice point")
        dead = [
            all(label == DEAD for row in choices for label, _ in row.prob) for choices in rows
        ]
        dead_changes = {i for i in range(keep) if dead[i] != self._dead[i]}
        # Keep identical logical shapes/strides for the original NumPy reduction.
        a = min(self.maxa, width)
        if hasattr(self, "patch_buffers"):
            D, b, bonus = self.patch_buffers(planner, n, width, keep, a)
        else:
            D = np.zeros((n, width, n))
            b = np.full((n, width), -np.inf)
            bonus = np.zeros_like(b)
            D[:keep, :a, :keep] = self.D[:keep, :a, :keep]
            b[:keep, :a] = self.b[:keep, :a]
            bonus[:keep, :a] = self.bonus[:keep, :a]
        self.refresh = set()
        self.dirty.update(range(keep, self.n))
        changed = set()
        outside = [[] for _ in rows]
        for i in range(keep):
            # Candidate insertion/removal can change the fitted row alone.
            # Only re-index a surviving action if a former target moved.
            sizes = len(rows[i]), len(old[i])
            for j in range(min(*sizes)):
                r = old[i][j]
                if r is not rows[i][j]:
                    changed.add((i, j))
                elif keep < self.n or dead_changes:
                    for label in r.coefficient:
                        kind, k = self.resolve(i, label)
                        if kind == "known":
                            if k >= keep:
                                changed.add((i, j))
                                break
                            if k in dead_changes:
                                self.refresh.add((i, j))
            if sizes[0] < sizes[1]:
                D[i, sizes[0] :].fill(0)
                b[i, sizes[0] :].fill(-np.inf)
                bonus[i, sizes[0] :].fill(0)
                self.dirty.update((i, j) for j in range(*sizes))
            changed.update((i, j) for j in range(sizes[1], sizes[0]))
            for j, target, weight in self._outside[i]:
                if j >= sizes[0] or (i, j) in changed:
                    continue
                dst = new_ix.get(target)
                if dst is None:
                    outside[i].append((j, target, weight))
                else:
                    D[i, j, dst] += weight
                    self.dirty.add((i, j))
                    if dead[dst]:
                        self.refresh.add((i, j))
                    planner.metrics["incoming_relinked"] += 1
        self.n, self.maxa = n, width
        self.groups, self.rows = groups, rows
        self.points, self.point_ix = pts, new_ix
        self._dead, self._outside = dead, outside
        self.D, self.b, self.bonus = D, b, bonus
        self.hints.clear()
        self.hint_sources.clear()
        self.root_choice = None
        changed.update((i, j) for i in range(keep, n) for j in range(len(rows[i])))
        self.dirty.update(changed)
        self.refresh.update(changed)
        for i, j in sorted(changed):
            D[i, j].fill(0)
            self._index_row(i, j, rows[i][j])
        # Preserve the order of the original floating point additions.
        for i in {i for i, j in changed if i < keep}:
            outside[i].sort(key=lambda edge: edge[0])
        for key in list(planner.chain_cache):
            if key[0] is self:
                del planner.chain_cache[key]
        planner.metrics["graph_patches"] += 1
        planner.metrics["index_rows_retained"] += sum(map(len, rows)) - len(changed)

    def products_for(self, i, action, weight):
        # Even in a replayed layer, unchanged branches keep their products.
        # The ordered merge must still run because first-arrival masks can change.
        hit = self.products.get(i)
        if hit and hit[:2] == (action, weight):
            self.reused += len(hit[2])
            return hit[2]
        row = self.rows[i][action]
        edges = [
            (i, self.resolve(i, e[0]), weight, weight * p, row.front.get(e, {}))
            for e, p in row.prob.items()
        ]
        self.products[i] = (action, weight, edges)
        return edges

    def capture(self, chain):
        self.snapshots.append(checkpoint(chain))

    def remember(self, chain, selected):
        self.end = chain
        self.dirty.clear()
        self.previous = tuple(selected)

    def resume(self, planner, selected):
        # A previously unknown destination can change the first-arrival table.
        # Keep only complete layers strictly before the first changed source.
        self.reused = 0
        for i, (action, _, _) in list(self.products.items()):
            if i in self.dirty or (i, action) in self.dirty:
                del self.products[i]
        safe = 0
        for before in self.snapshots:
            if any(
                i in self.dirty
                or i >= self.n
                or self.previous[i] != selected[i]
                or (i, int(selected[i])) in self.dirty
                for i in before.mass
            ):
                break
            safe += 1
        if safe:
            chain = checkpoint(self.snapshots[safe] if safe < len(self.snapshots) else self.end)
        else:
            chain = ForwardChain(self.root)
        saved = sum(map(len, chain.layers))
        self.snapshots = self.snapshots[:safe]
        for _ in range(safe, planner.c.depth):
            if not chain.mass:
                break
            self.snapshots.append(checkpoint(chain))
            chain.advance(self, selected)
        self.remember(chain, selected)
        planner.metrics["products_reused"] += self.reused
        result = chain.save(planner, self, selected)
        planner.metrics["chain_expanded_nodes"] -= saved
        planner.metrics["prefix_nodes_reused"] += saved
        return result
