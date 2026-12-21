"""One value field in physical feature space, shared by every planning scale."""

from dataclasses import dataclass
from functools import lru_cache
from math import floor, isfinite

from .coordinates import exponent, integer_vector
from .graph import FAIL, GOAL
from .uncertainty import mix


@dataclass(frozen=True)
class AnchorRegion:
    """Fixed absorbing box in physical feature coordinates, lower <= x < upper."""

    lower: tuple
    upper: tuple
    value: float

    def __post_init__(self):
        lo, hi = tuple(map(float, self.lower)), tuple(map(float, self.upper))
        if (
            not lo
            or not all(a < b for a, b in zip(lo, hi, strict=True))
            or not isfinite(self.value)
        ):
            raise ValueError("invalid anchor box or value")
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", hi)

    def contains(self, feature):
        return all(a <= x < b for a, x, b in zip(self.lower, feature, self.upper, strict=True))


@dataclass(frozen=True, slots=True)
class Estimate:
    value: float
    variance: float
    revision: int


@lru_cache(maxsize=32768)
def _address(local, width):
    """Geometry only. A later write never needs to invalidate this index."""
    return tuple(((x + w // 2) // w) * w for x, w in zip(local, width, strict=True))


class _CenterIndex:
    """Bit-packed axis/region incidence matrices for integer center queries.

    Each write adds one column in revision order. Its intersection across
    dimensions is a membership mask. The highest set bit wins. No pairwise
    box intersections, no copy of a value on a grid node.
    """

    def __init__(self, dimension):
        self.axes = [{} for _ in range(dimension)]
        self.records = []
        self.entries = 0

    def add(self, center, width, record):
        # Keep the optional fast index bounded even for arbitrary exponents.
        if len(self.records) >= 4096 or max(width) > 32 or self.entries > 32768:
            return False
        bit = 1 << len(self.records)
        self.records.append(record)
        for axis, x, w in zip(self.axes, center, width, strict=True):
            left = x - w // 2
            old = len(axis)
            for k in range(left, left + w):
                axis[k] = axis.get(k, 0) | bit
            self.entries += len(axis) - old
        return True

    def matches(self, center):
        mask = -1
        for axis, x in zip(self.axes, center, strict=True):
            mask &= axis.get(x, 0)
            if not mask:
                break
        return mask

    def lookup(self, center):
        mask = self.matches(center)
        return self.records[mask.bit_length() - 1] if mask else None


class RegionField:
    """Index dyadic boxes by width and center in units of the finest grid.

    For each occupied width a query hits at most one box. Neither the order
    of scale creation nor the path used to reach a scale determines its value.
    """

    def __init__(self, frame, anchors=(), anchor_at=None):
        self.frame = frame
        self.anchors = tuple(anchors)
        self.anchor_at = anchor_at
        self.dimension = len(frame.h)
        if any(len(a.lower) != self.dimension for a in self.anchors):
            raise ValueError("anchor dimension mismatch")
        self.revision = 0
        self._boxes = {}
        self._views = {}
        self._ordinary = set()
        self._fixed = {}
        self._index = None
        self._pages = []
        self._indexed_records = 0
        self.inherited_through = 0
        self._next_compaction = 1024

    def start_queries(self):
        # Wide regions keep the exact hash-by-width path. Long histories
        # get bounded pages so that a single bitset never grows indefinitely.
        if self._index is None and self.revision == 0:
            self._index = _CenterIndex(self.dimension)

    def view(self, exp):
        key = exponent(exp, self.dimension)
        if key not in self._views:
            factory = getattr(self, "view_type", RegionView)
            self._views[key] = factory(self, tuple(1 << j for j in key))
        return self._views[key]

    def _anchor(self, feature):
        if self.anchor_at is not None:
            v = self.anchor_at(feature)
            if v is not None:
                if not isfinite(v):
                    raise ValueError("nonfinite anchor")
                return float(v)
        for a in reversed(self.anchors):
            if a.contains(feature):
                return float(a.value)
        return None

    def _latest(self, local):
        # Integer center queries use exact floor division, even at negative ties.
        if self._index is not None:
            result = self._index.lookup(local)
            if result is None and self._pages:
                for page in reversed(self._pages):
                    result = page.lookup(local)
                    if result is not None:
                        break
            return result
        newest = None
        for width, table in self._boxes.items():
            center = _address(local, width)
            item = table.get(center)
            if item is not None and (newest is None or item.revision > newest.revision):
                newest = item
        return newest

    @property
    def box_count(self):
        return sum(len(t) for t in self._boxes.values())

    def _index_record(self, c, w, item):
        if self._index is None:
            return
        if not self._index.add(c, w, item):
            if max(w) > 32:
                self._index = None
                self._pages.clear()
                self._indexed_records = 0
                return
            self._pages.append(self._index)
            self._index = _CenterIndex(self.dimension)
            self._index.add(c, w, item)
        self._indexed_records += 1

    def _store(self, c, w, item):
        self.revision = item.revision
        self._boxes.setdefault(w, {})[c] = item
        self._index_record(c, w, item)

    def _covering(self, c):
        if self._index is None:
            for w, table in self._boxes.items():
                item = table.get(_address(c, w))
                if item is not None:
                    yield item
            return
        for page in (self._index, *reversed(self._pages)):
            mask = page.matches(c)
            while mask:
                i = mask.bit_length() - 1
                yield page.records[i]
                mask ^= 1 << i

    def compact(self):
        """Remove only boxes proven invisible everywhere, then repack by write order."""
        live = {v.revision: (c, w, v) for w, t in self._boxes.items() for c, v in t.items()}
        removed = 0
        for c, w, v in tuple(live.values()):
            for later in self._covering(c):
                if later.revision <= v.revision or later.revision not in live:
                    continue
                other, width, _ = live[later.revision]
                # Doubled coordinates protect half cells, including negative ties.
                if all(
                    2 * abs(x - y) + a <= b
                    for x, y, a, b in zip(c, other, w, width, strict=True)
                ):
                    del self._boxes[w][c]
                    del live[v.revision]
                    removed += 1
                    break
        self._boxes = {w: t for w, t in self._boxes.items() if t}
        if self._index is not None and self._indexed_records != len(live):
            self._index = _CenterIndex(self.dimension)
            self._pages.clear()
            self._indexed_records = 0
            for revision in sorted(live):
                self._index_record(*live[revision])
        self._next_compaction = self.revision + max(1024, len(live))
        return removed

    def finish_action(self, *, periodic=False):
        """Mark inherited estimates. Never replay a Bellman update on an actual step."""
        self.inherited_through = self.revision
        n = self.box_count
        # On ordinary short flights a periodic sweep cost more than it saved.
        # Repack under index pressure or after repeated overwrites of the same box.
        due = (periodic or bool(self._pages)) and self.revision >= self._next_compaction
        if due or self._indexed_records - n >= max(64, n // 2):
            return self.compact()
        return 0

    def partition(self):
        """Optional disjoint snapshot of ordinary boxes, independent of the live field."""
        from .partition import Partition

        result = Partition(self.dimension)
        records = sorted(
            (v.revision, c, w, v) for w, t in self._boxes.items() for c, v in t.items()
        )
        for _, c, w, v in records:
            result.store(c, w, v)
        result.finish_action()
        return result

    def read(self, feature, default=None):
        """Read a continuous point, including points away from lattice centers."""
        local = self.frame.local(feature)
        anchor = self._anchor(feature)
        if anchor is not None:
            return anchor
        newest = None
        for width, table in self._boxes.items():
            # Dividing a physical boundary by h can round to just below a
            # half-cell. Compare in the original coordinates without a tolerance.
            center = []
            for x, u, w, o, h in zip(feature, local, width, self.frame.origin, self.frame.h):
                base = floor(u / w) * w
                split = o + h * (base + w / 2)
                center.append(base + w if x >= split else base)
            center = tuple(center)
            item = table.get(center)
            if item is not None and (newest is None or item.revision > newest.revision):
                newest = item
        return default if newest is None else newest.value


class RegionView:
    """A graph stores only a coordinate adapter. Estimates live in RegionField."""

    def __init__(self, field, width):
        self.field = field
        self.width = width
        self._centers = {}
        self.variances = VarianceView(self)

    def center(self, point):
        point = tuple(point)
        if point not in self._centers:
            point = integer_vector(point, len(self.width))
            self._centers[point] = tuple(k * w for k, w in zip(point, self.width))
        return self._centers[point]

    def bounds(self, point):
        c = self.center(point)
        return tuple(
            self.field.frame.physical([x - w / 2 for x, w in zip(c, self.width)])
        ), tuple(self.field.frame.physical([x + w / 2 for x, w in zip(c, self.width)]))

    def anchor(self, point):
        f = self.field
        if not f.anchors and f.anchor_at is None:
            return None
        center = self.center(point)
        if center in f._ordinary:
            return None
        if center in f._fixed:
            return f._fixed[center]
        value = f._anchor(f.frame.physical(center))
        if value is None:
            f._ordinary.add(center)
        elif f._index is not None:
            f._fixed[center] = value
        return value

    def _stop(self, point, value, chain, contribution):
        if value > 0 and contribution > 0:
            chain.anchors.add(("region", self.center(point)))
        if value == 1.0:
            return GOAL
        if value == -1.0:
            return FAIL
        return ("anchor", value)

    def absorb(self, graph, chain, edges):
        # A coarse root may be an anchor even when the real state is not.
        # All other anchors stop on arrival, before admission or interpolation.
        if len(chain.layers) == 1:
            point = graph.points[graph.root]
            value = self.anchor(point)
            if value is not None:
                yield graph.root, self._stop(point, value, chain, 1.0), 1.0, 1.0, {}
                return
        for edge in edges:
            i, target, weight, mass, _ = edge
            kind, key = target
            if kind in ("known", "unknown"):
                point = graph.points[key] if kind == "known" else key
                value = self.anchor(point)
                if value is not None:
                    yield i, self._stop(point, value, chain, mass), weight, mass, {}
                    continue
            yield edge

    def lookup(self, point):
        fixed = self.anchor(point)
        if fixed is not None:
            return Estimate(fixed, 0.0, 0)
        return self.field._latest(self.center(point))

    def get(self, point, default=None):
        record = self.lookup(point)
        return default if record is None else record.value

    def __contains__(self, point):
        return self.lookup(point) is not None

    def __getitem__(self, point):
        record = self.lookup(point)
        if record is None:
            raise KeyError(point)
        return record.value

    def _previous(self, point, center):
        return self.field._latest(center)

    def update_region(self, point, incoming, p, variance=0.0):
        """Use the current center estimate, then update just this physical box."""
        if not (isfinite(incoming) and 0 <= p <= 1 and isfinite(variance) and variance >= 0):
            raise ValueError("invalid region update")
        fixed = self.anchor(point)
        if fixed is not None:
            return fixed
        f = self.field
        c = self.center(point)
        old = self._previous(point, c)
        if old is not None:
            variance = mix(variance, old.variance, old.value - incoming, p)
            incoming = p * old.value + (1 - p) * incoming
        item = Estimate(float(incoming), float(variance), f.revision + 1)
        f._store(c, self.width, item)
        return item.value


class VarianceView:
    def __init__(self, view):
        self.view = view

    def get(self, point, default=None):
        record = self.view.lookup(point)
        return default if record is None else record.variance

    def __getitem__(self, point):
        record = self.view.lookup(point)
        if record is None:
            raise KeyError(point)
        return record.variance
