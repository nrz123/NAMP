"""Incremental, trajectory-local face evidence for a fixed, stationary joint grid."""

from time import process_time_ns

import numpy as np

from .graph import stopped_cells
from .joint_fast import SparseFaces
from .passage import classify


class GrowingFaces(SparseFaces):
    """Fast path for an unchanged prefix followed by appended coarse states."""

    def patch(self, planner, groups, rows, points):
        n = self.n
        if not (
            len(points) > n
            and points[:n] == self.points
            and all(
                len(a) == len(b) and all(x is y for x, y in zip(a, b))
                for a, b in zip(rows, self.rows)
            )
        ):
            return super().patch(planner, groups, rows, points)
        size = len(points)
        width = max(self.maxa, max(map(len, rows[n:])))
        D, b, bonus = self.patch_buffers(planner, size, width, n, self.maxa)
        self.D, self.b, self.bonus = D, b, bonus
        self.n, self.maxa = size, width
        self.groups, self.rows = groups, rows
        self.points = points
        self.point_ix.update((points[i], i) for i in range(n, size))
        if len(self.point_ix) != size:
            raise ValueError("duplicate coarse point")
        self._dead = list(self._dead) + stopped_cells(rows[n:])
        self.refresh = set()
        for i, outside in enumerate(self._outside):
            if not outside:
                continue
            kept = []
            for j, target, weight in outside:
                dst = self.point_ix.get(target)
                if dst is None:
                    kept.append((j, target, weight))
                else:
                    D[i, j, dst] += weight
                    self.dirty.add((i, j))
                    if self._dead[dst]:
                        self.refresh.add((i, j))
                    planner.metrics["incoming_relinked"] += 1
            self._outside[i] = kept
        self._outside.extend([] for _ in range(n, size))
        self.hints.clear()
        self.hint_sources.clear()
        self.root_choice = None
        for i in range(n, size):
            for j, r in enumerate(rows[i]):
                self.refresh.add((i, j))
                self.dirty.add((i, j))
                self._index_row(i, j, r)
        self._reset()
        self._best.clear()
        self.snapshots.clear()
        for key in list(planner.chain_cache):
            if key[0] is self:
                del planner.chain_cache[key]
        planner.metrics["graph_patches"] += 1
        planner.metrics["index_rows_retained"] += sum(map(len, rows[:n]))
        planner.metrics["appended_points"] += size - n


class Evidence:
    """One per episode and control block. No state handles, policy or values survive."""

    def __init__(self):
        self.sources = {}
        self.edges = {}
        self.boxes = {}


class ReuseBallots:
    """The sampling plan is always rebuilt. Only identical subedges may be reused."""

    def inside(self, p, c):
        if c not in self.enclosed:
            low, high = self.extrema[c]
            self.enclosed[c] = all(
                o - r < a and b < o + r
                for o, r, a, b in zip(p.window.origin, p.window.rules.radii, low, high)
            )
        return self.enclosed[c]

    def prepare_paths(self, p, cells):
        if not hasattr(self, "enclosed"):
            self.enclosed = {}
        store = self.store.sources
        missing = []
        for c in cells:
            if c in self.probes:
                continue
            item = store.get(c)
            if item is None:
                missing.append(c)
            elif p.window.contains(item[0][0][0, 0]):
                self.probes[c], self.extrema[c] = item
                p.metrics["retained_sources"] += 1
            else:
                self.probes[c] = None
        if missing:
            super().prepare_paths(p, missing)
            for c in missing:
                if self.probes[c] is not None:
                    store[c] = self.probes[c], self.extrema[c]

    def evidence_key(self, p, c, exp, dest, box):
        return c, exp, dest

    def edge_votes(self, p, exp, faces):
        faces = [(a, s, b, tuple(dict.fromkeys(draws))) for a, s, b, draws in faces]
        self.prepare_paths(p, dict.fromkeys(c for *_, draws in faces for c in draws))
        w, view, store = p.window, p.regions.view(exp), self.store
        pairs, boxes, votes, keys = [], [], {}, []
        for axis, sign, dest, draws in faces:
            key = exp, dest
            lower, upper, _ = w._bounds(axis, dest[axis], view.width[axis])
            for c in draws:
                if self.probes[c] is None:
                    continue
                low, high = self.extrema[c]
                if (sign > 0 and high[axis] < lower) or (sign < 0 and low[axis] >= upper):
                    continue
                box = store.boxes.get(key)
                if box is None:
                    box = store.boxes[key] = w.grid.box(view.center(dest), view.width)
                token = self.evidence_key(p, c, exp, dest, box)
                old = store.edges.get(token)
                if old is not None and self.inside(p, c):
                    votes[c, dest] = old[0]
                    p.metrics["passage_only_votes"] += old[1]
                    p.metrics["retained_votes"] += 1
                else:
                    keys.append(token)
                    pairs.append((c, dest))
                    boxes.append(box)
        if pairs:
            paths, events = zip(*(self.probes[c] for c, _ in pairs))
            labels, only = classify(
                np.stack(paths),
                np.stack(events),
                np.array([b.lo for b in boxes]),
                np.array([b.hi for b in boxes]),
                np.asarray(w.origin),
                np.asarray(w.rules.radii),
                w.grid.domain.disks,
            )
            p.metrics["passage_only_votes"] += int(only.sum())
            p.metrics["fresh_votes"] += len(pairs)
            for (c, dest), token, label, flag in zip(pairs, keys, labels, only, strict=True):
                votes[c, dest] = label
                # Both the old and new window must enclose all physical substeps.
                # A clipped passage must be classified again at its current origin.
                if self.inside(p, c):
                    store.edges[token] = label, int(flag)
        for a, s, d, cells in faces:
            yield a, s, d, [votes.get((c, d)) for c in cells]


class TimedGraph:
    def partition_model(self, p, lower, exp):
        start = process_time_ns()
        g = super().partition_model(p, lower, exp)
        p.metrics["graph_ns"] += process_time_ns() - start
        return g
