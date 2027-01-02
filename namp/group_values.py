"""Signed regional values for grouped state planning.

A bank holds physical boxes in one subspace. A record always refers to one
chosen action, with the loss and gain kept together through transfer and fusion.
"""

from dataclasses import dataclass
from math import isclose, isfinite

import numpy as np

from .coordinates import FineFrame, nearest_vertex
from .domain import BoxIndex, Grid, StateDomain
from .graph import FAIL, GOAL, event_of
from .regions import RegionField, RegionView, _coarser
from .uncertainty import backup, mix


@dataclass(frozen=True, slots=True)
class Pair:
    negative: float
    positive: float
    variance: float = 0.0

    @property
    def value(self):
        return self.negative + self.positive

    def scaled(self, ratio):
        return Pair(self.negative * ratio, self.positive * ratio, self.variance * ratio**2)

    def fuse(self, old, p):
        q = 1 - p
        return Pair(
            p * old.negative + q * self.negative,
            p * old.positive + q * self.positive,
            mix(self.variance, old.variance, old.value - self.value, p),
        )


def signed(value):
    return Pair(min(0.0, value), max(0.0, value))


def average(entries):
    """Total variance of a mixture, including disagreement between its members."""
    if len(entries) == 1:
        return entries[0][1]
    total = sum(w for w, _ in entries)
    n = sum(w * v.negative for w, v in entries) / total
    p = sum(w * v.positive for w, v in entries) / total
    var = sum(w * (v.variance + (v.value - (n + p)) ** 2) for w, v in entries)
    return Pair(n, p, var / total)


def select(seq, axes):
    return tuple(seq[i] for i in axes)


class Bank:
    def __init__(self, field, axes):
        self.axes = axes
        d = field.grid.domain
        disks = []
        for i, j, r in d.disks:
            if (i in axes) != (j in axes):
                raise ValueError("keep a constrained disk in one group")
            if i in axes:
                disks.append((axes.index(i), axes.index(j), r))
        periodic = tuple(axes.index(i) for i in d.periodic if i in axes)
        self.domain = StateDomain(select(d.intervals, axes), tuple(disks), periodic)
        self.records = {}
        self.recenter(field.frame)
        self.index = BoxIndex(self.grid)

    def recenter(self, frame):
        chart = FineFrame(select(frame.h, self.axes), select(frame.origin, self.axes))
        self.grid = Grid(chart, self.domain, moving=True)
        if hasattr(self, "index"):
            self.index.grid = self.grid
        self.cache = {}

    def box(self, center, width):
        return self.grid.box(select(center, self.axes), select(width, self.axes))

    def lookup(self, dst):
        if dst not in self.cache:
            found = None, False
            for src, value in self.index.matches(dst):
                if _coarser(src.width, dst.width):
                    fraction = self.grid.fraction(src, dst)
                    if not fraction:
                        continue
                    value = value.scaled(fraction ** (1 / len(self.axes)))
                elif not self.grid.covers(src, dst.mid):
                    continue
                found = value, src == dst
                break
            self.cache[dst] = found
        return self.cache[dst]

    def write(self, box, incoming, p):
        old, _ = self.lookup(box)
        result = incoming if old is None else incoming.fuse(old, p)
        self.records.pop(box, None)
        self.records[box] = result
        self.index.add(box, result)
        self.cache.clear()

    def compact(self):
        self.index = BoxIndex(self.grid)
        for box, value in self.records.items():
            self.index.add(box, value)


class GroupView(RegionView):
    """Fine keys are actual features. Quantization is only a regional address."""

    def __init__(self, field, width):
        super().__init__(field, width)
        self.exact = max(width) == 1
        self.addresses = {}
        self.pending = None
        self.cache = {}

    def center(self, point):
        if not self.exact:
            return super().center(point)
        if point not in self._centers:
            local = self.field.frame.local(point)
            self._centers[point] = self.field.grid.fine(nearest_vertex(local), local)
        return self._centers[point]

    def physical_center(self, point):
        return point if self.exact else super().physical_center(point)

    def _anchor_value(self, point):
        if self.exact:
            return self.field._anchor(point)
        return super()._anchor_value(point)

    def boxes(self, point):
        c = self.center(point)
        if c not in self.addresses:
            self.addresses[c] = tuple(b.box(c, self.width) for b in self.field.banks)
        return self.addresses[c]

    def initial_pair(self, point, variance=0.0):
        positive, negative = self.initial_parts(point)
        return Pair(negative, positive, variance)

    def _query(self, point):
        hit = self.cache.get(point)
        if hit is not None and hit[0] == self.field.revision:
            return hit[1]
        fixed = self.anchor(point)
        if fixed is not None:
            result = signed(fixed), "anchor"
        elif not self.field.revision:
            result = self.initial_pair(point, self.field.unknown_variance), "missing"
        else:
            rows = []
            source = "local"
            prior = None
            for bank, box in zip(self.field.banks, self.boxes(point), strict=True):
                item, local = bank.lookup(box)
                if item is None:
                    if prior is None:
                        prior = self.initial_pair(point, self.field.unknown_variance)
                    item = prior
                    source = "missing"
                elif not local and source != "missing":
                    source = "inherited"
                rows.append((1.0, item))
            if prior is not None and all(item is prior for _, item in rows):
                result = prior, source
            else:
                result = average(rows), source
        self.cache[point] = self.field.revision, result
        return result

    def vector(self, point):
        return self._query(tuple(point))[0]

    def provenance(self, point):
        return self._query(tuple(point))[1]

    def lookup(self, point):
        item, source = self._query(tuple(point))
        return None if source == "missing" else item

    def get(self, point, default=None):
        return self.vector(point).value

    def moments(self, point, prior):
        item = self.vector(point)
        return item.value, item.variance

    def prepare(self, points):
        for point in points:
            self._query(point)

    def gather(self, points):
        return np.fromiter((self.vector(p).value for p in points), float)

    def action(self, graph, i, row):
        """The two expectations use the very same probability row."""
        if row.rewards:
            raise ValueError("grouped flight currently supports terminal rewards only")
        loss, gain = -row.cost, 0.0
        for lab, weight in row.coefficient.items():
            kind = event_of(lab)
            if kind == GOAL:
                gain += weight
            elif kind == FAIL:
                loss -= weight
            elif kind is None and weight:
                tag, key = graph.resolve(i, lab)
                if tag == "known":
                    fixed = graph.stopped_boundary(key)
                    if fixed is not None:
                        loss += weight * min(fixed, 0)
                        gain += weight * max(fixed, 0)
                        continue
                    key = graph.points[key]
                item = self.vector(key)
                loss += weight * item.negative
                gain += weight * item.positive
        return float(loss), float(gain)

    def write_layer(self, samples, p):
        """One write per group box per depth, after evaluating all siblings."""
        if not 0 <= p <= 1:
            raise ValueError("invalid fusion weight")
        buckets = [{} for _ in self.field.banks]
        for key, mass, item in samples:
            if not all(map(isfinite, (mass, item.negative, item.positive, item.variance))):
                raise ValueError("nonfinite group update")
            if item.negative > 0 or item.positive < 0 or item.variance < 0 or mass < 0:
                raise ValueError("invalid group update")
            if not mass or self.anchor(key) is not None:
                continue
            for bucket, box in zip(buckets, self.boxes(key), strict=True):
                bucket.setdefault(box, []).append((mass, item))
        for bank, bucket in zip(self.field.banks, buckets, strict=True):
            for box, entries in bucket.items():
                bank.write(box, average(entries), p)
                self.field.revision += 1

    def backup_action(self, graph, i, row, q, variance, p):
        key = graph.points[i]
        if graph.dead(i) or self.anchor(key) is not None:
            # A state-specific boundary must never freeze all states sharing X, V or R.
            return
        item = Pair(*self.action(graph, i, row), variance)
        if not isclose(item.value, q, abs_tol=1e-10):
            raise ArithmeticError("signed channels disagree with action score")
        if hasattr(graph, "blend_route"):
            item = graph.blend_route(i, item)
        if self.pending is None:
            self.write_layer([(key, 1.0, item)], p)
        else:
            mass, samples = self.pending
            samples.append((key, mass[i], item))

    def backup_layer(self, graph, mass, cfg, decay):
        samples = []
        self.pending = mass, samples
        try:
            for i in mass:
                backup(graph, i, cfg, decay)
        finally:
            self.pending = None
        self.write_layer(samples, cfg.value_fusion_p)

    def update_region(self, point, incoming, p, variance=0.0):
        raise TypeError("use write_layer with explicit negative and positive values")


class GroupField(RegionField):
    """World-coordinate value banks survive local chart changes."""

    view_type = GroupView

    def __init__(self, *args, groups, unknown_variance, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.moving or not groups or not all(groups):
            raise ValueError("expected nonempty groups and a moving regional chart")
        if sorted(i for axes in groups for i in axes) != list(range(self.dimension)):
            raise ValueError("value groups must partition the state")
        self.unknown_variance = unknown_variance
        self.banks = tuple(Bank(self, axes) for axes in groups)

    def recenter(self, frame):
        if self.frame != frame:
            super().recenter(frame)
            for bank in self.banks:
                bank.recenter(frame)

    def release_queries(self):
        for view in self._views.values():
            view.cache.clear()
            view.fixed.clear()
            view.initials.clear()
            view.addresses.clear()
            view._centers.clear()
        for bank in self.banks:
            bank.cache.clear()

    def read(self, feature, default=None):
        item = self.view((0,) * self.dimension).lookup(tuple(feature))
        return default if item is None else item.value

    @property
    def box_count(self):
        return sum(len(b.records) for b in self.banks)

    def compact(self):
        for bank in self.banks:
            bank.compact()
        return 0

    def finish_action(self, *, periodic=False):
        self.inherited_through = self.revision
        return self.compact()

    def partition(self):
        raise NotImplementedError("inspect the separate banks instead of a joint partition")
