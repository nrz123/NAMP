"""Fixed joint grids. Avoid materializing unused neighbors and unrelated values."""

import numpy as np

from .domain import disk_area
from .entry import EntryView
from .fixed_grid import Window
from .focused import FocusedFine, concentrate
from .group_values import signed
from .refinement import SingleWeightFaces


class NeighborWindow(Window):
    """Reuse one-dimensional clipped bounds. Keep draw order and joint tests."""

    def __init__(self, planner):
        super().__init__(planner)
        self.intervals_by_axis = [{} for _ in self.origin]

    def _bounds(self, axis, x, w):
        cache = self.intervals_by_axis[axis]
        key = x, w
        if key not in cache:
            # Grid.box clips each axis independently before computing volume.
            grid = self.grid
            h, o = grid.frame.h[axis], grid.frame.origin[axis]
            interval = grid.domain.intervals[axis]
            c = x * w + (w - 1) / 2
            lo, hi = o + (c - w / 2) * h, o + (c + w / 2) * h
            if interval is not None:
                if w >= 1 << grid.axes[axis]:
                    lo, hi = interval
                else:
                    lo, hi = max(lo, interval[0]), min(hi, interval[1])
            lo, hi = float(lo), float(hi)
            ok = hi > lo and abs((hi + lo) / 2 - self.origin[axis]) <= self.rules.radii[axis]
            cache[key] = lo, hi, ok
        return cache[key]

    def faces(self, point, exp, view):
        if self.grid.periodic or not self.face_design:
            yield from super().faces(point, exp, view)
            return
        ranges = self.intervals(point, exp)
        if ranges is None:
            return
        shared = self.face_design(self, ranges)
        bounds = [self._bounds(i, x, view.width[i]) for i, x in enumerate(point)]
        invalid = sum(not b[2] for b in bounds)
        for i, (low, high) in enumerate(ranges):
            if invalid > int(not bounds[i][2]):
                continue
            if i in self.fine_ranges and exp[i] >= self.grid.axes[i]:
                continue
            for sign in (-1, 1):
                x = point[i] + sign
                if i in self.fine_ranges:
                    a, b = self.fine_ranges[i]
                    if x * view.width[i] > b or (x + 1) * view.width[i] <= a:
                        continue
                candidate = self._bounds(i, x, view.width[i])
                if not candidate[2]:
                    continue
                # A nonempty rectangle can still be outside a constrained disk.
                for j, k, radius in self.grid.domain.disks:
                    x0, x1, _ = candidate if i == j else bounds[j]
                    y0, y1, _ = candidate if i == k else bounds[k]
                    if not disk_area(x0, x1, y0, y1, radius):
                        break
                else:
                    dest = (*point[:i], x, *point[i + 1 :])
                    yield i, sign, dest, shared(i, high if sign == 1 else low)


class JointReads(EntryView):
    """One bank already holds the full vector, including the variance."""

    def _query(self, point):
        revision = self.field.revision
        hit = self.cache.get(point)
        if hit is not None and hit[0] == revision:
            return hit[1]
        fixed = self.anchor(point)
        if fixed is not None:
            result = signed(fixed), "anchor"
        else:
            item, local = (
                self.field.banks[0].lookup(self.boxes(point)[0]) if revision else (None, False)
            )
            if item is None:
                result = self.initial_pair(point, self.field.unknown_variance), "missing"
            else:
                result = item, "local" if local else "inherited"
        self.cache[point] = revision, result
        return result


class RowValues:
    def scores(self, i=None, values=None):
        if i is not None and values is None:
            # Keep the original matrix shape, dot-product order, external
            # scatter and stopped-state semantics. D changes after admission.
            values = np.zeros(self.n)
            for k in np.flatnonzero(self.D[i].any(axis=0)):
                values[k] = self.read(k)
        return super().scores(i, values)


class SparseFine(RowValues, FocusedFine):
    pass


class SparseFaces(RowValues, SingleWeightFaces):
    """Reuse only prior offsets and backward masks of the identical prefix."""

    offsets = None

    def patch(self, planner, groups, rows, points):
        if self.offsets is not None:
            # Backward tests depend only on earlier nodes, even when a new
            # target of an old edge becomes known later in the chain.
            for i, (new, old) in enumerate(zip(rows, self.rows)):
                if (
                    points[i] != self.points[i]
                    or len(new) != len(old)
                    or any(a is not b for a, b in zip(new, old))
                ):
                    self.offsets = self.offsets[:i]
                    break
            self.offsets = self.offsets[: len(rows)]
        super().patch(planner, groups, rows, points)

    def policy_weights(self, scores):
        key = (
            self.iteration,
            self.rules.preference,
            self.policy.temperature,
            self.policy.decay,
        )
        if key != getattr(self, "offset_key", None):
            self.offset_key = key
            self.offsets = None
        keep = 0 if self.offsets is None else len(self.offsets)
        offsets = np.zeros_like(scores)
        if keep:
            width = min(offsets.shape[1], self.offsets.shape[1])
            offsets[:keep, :width] = self.offsets[:, :width]
        self.apply_preferences(offsets, keep)
        self.offsets = offsets
        scores += offsets
        return concentrate(scores, self.policy, self.iteration, self.focus.concentration)
