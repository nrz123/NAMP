"""R188. Packed point/region incidence, with live references to region records."""

from math import isfinite

import numpy as np

from .coordinates import shift
from .graph import event_of
from .regions import Estimate, RegionField, RegionView, _coarser, _transfer
from .reuse import CachedModel, CachedUpdates


def winners(page, centers):
    """Row i is the intersection of d packed membership vectors; newest bit wins."""
    if len(centers) < 8:
        return [page.lookup(c) for c in centers]
    # Each entry is an arbitrary-width integer. Never coerce 4096 columns to int64.
    masks = np.asarray(
        [
            [axis.get(x, 0) for x in col]
            for axis, col in zip(page.axes, zip(*centers), strict=True)
        ],
        dtype=object,
    )
    matched = np.bitwise_and.reduce(masks, axis=0)
    records = page.records
    return [records[m.bit_length() - 1] if m else None for m in matched]


class MappedView(RegionView):
    def __init__(self, field, width):
        super().__init__(field, width)
        self.links = {}

    def prepare(self, points):
        """Populate only new rows. Unassigned and zero-valued records stay distinct."""
        missing = [p for p in points if p not in self.links]
        if not missing:
            return
        centers = [self.center(p) for p in missing]
        field = self.field
        if field.anchor_batch is not None and not field.anchors and len(centers) >= 8:
            chart = field.frame
            coords = np.asarray(centers, float)
            if not np.isfinite(coords).all():
                raise ValueError("nonfinite lattice center")
            fixed = field.anchor_batch(np.asarray(chart.origin) + np.asarray(chart.h) * coords)
            self.fixed.update(zip(missing, fixed, strict=True))
        else:
            fixed = [self.anchor(p) for p in missing]
        ordinary = []
        keys = []
        for point, center, value in zip(missing, centers, fixed, strict=True):
            if value is None:
                ordinary.append(center)
                keys.append(point)
            else:
                if not isfinite(value):
                    raise ValueError("nonfinite anchor")
                self.links[point] = Estimate(float(value), 0.0, 0)
        if keys:
            field.bind(self.links, keys, ordinary, self.width)

    def lookup(self, point):
        point = tuple(point)
        try:
            return self.links[point]
        except KeyError:
            self.prepare((point,))
            return self.links[point]

    def _previous(self, point, center):
        return self.lookup(point)

    def moments(self, point, prior):
        record = self.lookup(point)
        return (
            (self.initial(point), prior) if record is None else (record.value, record.variance)
        )

    def gather(self, points):
        points = tuple(points) if not isinstance(points, (tuple, list)) else points
        try:
            rows = list(map(self.links.__getitem__, points))
        except KeyError:
            self.prepare(dict.fromkeys(points))
            rows = list(map(self.links.__getitem__, points))
        if self.field.anchor_decay is None:
            return np.asarray([r.value if r is not None else 0.0 for r in rows], float)
        return np.asarray(
            [
                r.value if r is not None else self.initial(p)
                for p, r in zip(points, rows, strict=True)
            ],
            float,
        )


class MappedField(RegionField):
    """The forward map contains references only. The reverse map indexes queried centers."""

    view_type = MappedView

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        owner = getattr(self.anchor_at, "__self__", None)
        self.anchor_batch = (
            getattr(owner, "region_anchor_many", None)
            if self.grid is None
            and self.anchor_box is None
            and getattr(owner, "region_anchor", None) == self.anchor_at
            else None
        )
        self.rebound = self.bound = self.batches = self.batched = self.possible = 0
        self.release_queries()

    def release_queries(self):
        for view in self._views.values():
            view.links.clear()
            view.fixed.clear()
            view.initials.clear()
        self.slots = []
        self.columns = [{} for _ in range(self.dimension)]
        if self.grid is not None:
            from .domain import BoxIndex

            self.queries = BoxIndex(self.grid)

    def bind(self, links, points, centers, width):
        if self.grid is not None:
            for point, c in zip(points, centers, strict=True):
                box = self.grid.box(c, width)
                links[point] = self.physical_index.latest(box)
                self.queries.add(box, (links, point))
            self.bound += len(points)
            return
        if self._index is None or self._pages:
            rows = [self._latest(c) for c in centers]
        else:
            rows = winners(self._index, centers)
            if len(centers) >= 8:
                self.batches += 1
                self.batched += len(centers)
        self.bound += len(centers)
        for point, c, r in zip(points, centers, rows, strict=True):
            links[point] = self.project(c, width, r)
            bit = 1 << len(self.slots)
            self.slots.append((links, point, c, width))
            for axis, x in zip(self.columns, c, strict=True):
                axis[x] = axis.get(x, 0) | bit

    def _store(self, c, w, item):
        super()._store(c, w, item)
        if self.grid is not None:
            src = self.grid.box(c, w)
            self.possible += len(self.queries.rows)
            for dst, (links, point) in self.queries.matches(src):
                v = self.grid.inherit(src, dst, item)
                if v is not None:
                    links[point] = v
                    self.rebound += 1
            return
        # Intersect per-axis ranges of cached centers, including previous misses.
        # Large widths scan the occupied axis keys, never all coordinates in space.
        if not self.slots:
            return
        self.possible += len(self.slots)
        mask = -1
        edge = 0
        for axis, x, width in zip(self.columns, c, w, strict=True):
            if width == 1:
                mask &= axis.get(x, 0)
            else:
                left = x - width // 2
                right = left + width
                bits = 0
                if width <= len(axis):
                    for k in range(left, right):
                        bits |= axis.get(k, 0)
                else:
                    for k, b in axis.items():
                        if left <= k < right:
                            bits |= b
                # A finer cell centered exactly on the upper face also overlaps.
                if not self.legacy_regions:
                    face = axis.get(right, 0)
                    edge |= face
                    bits |= face
                mask &= bits
            if not mask:
                return
        while mask:
            i = mask.bit_length() - 1
            mask ^= 1 << i
            links, point, center, size = self.slots[i]
            if edge & (1 << i) and not _coarser(w, size):
                continue
            self.rebound += 1
            links[point] = (
                item if self.legacy_regions else _transfer(item, center, size, self.replay_r209)
            )


class MappedModel(CachedModel):
    def __init__(self, *args):
        self.pending = {}
        super().__init__(*args)

    def destination(self, i, label):
        key = self.points[i], label[1]
        if key not in self.targets:
            dst = shift(*key)
            self.targets[key] = dst
            self.pending[dst] = None
        return self.targets[key]

    def _index_row(self, i, j, row):
        super()._index_row(i, j, row)
        # Cross-validation samples often reach other points than training.
        if self.source_exp is None:
            for label, _ in row.validation:
                if event_of(label) is None:
                    self.destination(i, label)

    def refresh_bonus(self, beta, visits):
        if self.refresh or self.pending:
            self.pending.update(dict.fromkeys(self.points))
            self.regions.prepare(self.pending)
            self.pending.clear()
        super().refresh_bonus(beta, visits)

    def values(self):
        values = self.regions.gather(self.points)
        # Match Model.read even if an old overlapping box still carries a value.
        if self.stopped_value is not None:
            for i, dead in enumerate(self._dead):
                if dead:
                    values[i] = self.stopped_boundary(i)
        return values

    def _outside_values(self, points):
        return self.regions.gather(points)


class MappedUpdates(CachedUpdates):
    model_type = MappedModel
