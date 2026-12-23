"""One value field in physical feature space, shared by every planning scale."""

from dataclasses import dataclass
from functools import lru_cache
from math import floor, isfinite

from .anchor_decay import AnchorDecay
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

    def intersects(self, lower, upper):
        return all(
            a < hi and lo < b
            for a, b, lo, hi in zip(self.lower, self.upper, lower, upper, strict=True)
        )


@dataclass(frozen=True, slots=True)
class Estimate:
    value: float
    variance: float
    revision: int
    center: tuple = ()
    width: tuple = ()
    box: object = None  # Immutable physical support at write time on moving charts.


@lru_cache(maxsize=4096)
def _coarser(source, target):
    return source != target and all(a >= b for a, b in zip(source, target, strict=True))


def overlap_fraction(source, width, target, size):
    """Volume of the intersection divided by source volume, in finest units."""
    numerator = denominator = 1
    for c, w, x, s in zip(source, width, target, size, strict=True):
        # Work with doubled integer endpoints, even for half cells and huge offsets.
        length = min(2 * c + w, 2 * x + s) - max(2 * c - w, 2 * x - s)
        if length <= 0:
            return 0.0
        numerator *= length
        denominator *= 2 * w
    return numerator / denominator


def transferred(record, fraction, dimension):
    """Discount a raw source once. Preserve source geometry for coverage decisions."""
    rho = fraction if dimension == 1 else fraction ** (1 / dimension)
    return Estimate(
        record.value * rho,
        record.variance * rho**2,
        record.revision,
        record.center,
        record.width,
        record.box,
    )


def _transfer(record, center, width, replay_r209=False):
    """Project one raw estimate. A projected value is never written back on read."""
    if record is None or not _coarser(record.width, width):
        return record
    ratio = overlap_fraction(record.center, record.width, center, width)
    return transferred(record, ratio, 1 if replay_r209 else len(width))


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

    def overlapping(self, center, width, newest):
        # A finer dyadic cell can straddle a coarse face only at its center.
        # Include the unit just to its left on each axis, then check the boxes.
        mask = -1
        for axis, x in zip(self.axes, center, strict=True):
            mask &= axis.get(x, 0) | axis.get(x - 1, 0)
            if not mask:
                return newest
        while mask:
            bit = mask.bit_length() - 1
            r = self.records[bit]
            if newest is not None and r.revision <= newest.revision:
                break
            if _coarser(r.width, width) and overlap_fraction(r.center, r.width, center, width):
                return r
            mask ^= 1 << bit
        return newest


class RegionField:
    """Index dyadic boxes by width and center in units of the finest grid.

    Continuous points use center membership. A finer grid query also sees
    coarse boxes straddled by its cell. Only the most recent record wins.
    """

    def __init__(
        self,
        frame,
        anchors=(),
        anchor_at=None,
        legacy_regions=False,
        negative_intersection=False,
        *,
        anchor_box=None,
        anchor_decay=AnchorDecay(),
        anchor_distances=None,
        domain=None,
        replay_r209=False,
        moving=False,
    ):
        self.frame = frame
        self.replay_r209 = replay_r209 or legacy_regions
        self.grid = None
        self.moving = moving
        if moving and domain is None:
            from .domain import StateDomain

            domain = StateDomain((None,) * len(frame.h))
        if domain is not None and not legacy_regions:
            from .domain import BoxIndex, Grid

            self.grid = Grid(frame, domain, replay_r209=self.replay_r209, moving=moving)
            self.physical_index = BoxIndex(self.grid)
        self.anchors = tuple(anchors)
        self.anchor_at = anchor_at
        self.legacy_regions = legacy_regions
        self.negative_intersection = negative_intersection
        owner = getattr(anchor_at, "__self__", None)
        if anchor_box is None and getattr(owner, "region_anchor", None) == anchor_at:
            method = "region_anchor_box" if negative_intersection else "region_goal_box"
            anchor_box = getattr(owner, method, None)
        self.anchor_box = None if legacy_regions else anchor_box
        if anchor_distances is None and getattr(owner, "region_anchor", None) == anchor_at:
            anchor_distances = getattr(owner, "anchor_distances", None)
        self.anchor_distances = anchor_distances
        self.anchor_decay = (
            anchor_decay
            if not self.replay_r209 and (self.anchors or anchor_distances is not None)
            else None
        )
        self.dimension = len(frame.h)
        if any(len(a.lower) != self.dimension for a in self.anchors):
            raise ValueError("anchor dimension mismatch")
        self.revision = 0
        self._boxes = {}
        self._views = {}
        self._index = None
        self._pages = []
        self._indexed_records = 0
        self.inherited_through = 0
        self._next_compaction = 1024

    def recenter(self, frame):
        """Change the working lattice. Written boxes and revisions stay in world space."""
        if frame == self.frame:
            return
        if not self.moving or frame.h != self.frame.h:
            raise ValueError("only the local chart origin may change")
        from .domain import Grid

        self.frame = frame
        self.grid = Grid(frame, self.grid.domain, moving=True)
        self.physical_index.grid = self.grid
        if hasattr(self, "release_queries"):
            self.release_queries()
        for view in self._views.values():
            view.fixed.clear()
            view.initials.clear()
        self._views.clear()

    def start_queries(self):
        # Wide regions keep the exact hash-by-width path. Long histories
        # get bounded pages so that a single bitset never grows indefinitely.
        if self.grid is None and self._index is None and self.revision == 0:
            self._index = _CenterIndex(self.dimension)

    def view(self, exp):
        key = exponent(exp, self.dimension)
        if self.grid is not None:
            key = tuple(min(e, self.grid.axes.get(i, e)) for i, e in enumerate(key))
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

    def project(self, center, width, newest):
        """Keep the latest ordinary write, including coarse overlaps across a face."""
        if self.legacy_regions or not self._boxes:
            return newest
        if newest is None or newest.revision < self.revision:
            if self._index is not None:
                for page in (self._index, *reversed(self._pages)):
                    newest = page.overlapping(center, width, newest)
                    if newest is not None and newest.revision >= page.records[0].revision:
                        break
            else:
                for w, table in self._boxes.items():
                    if not _coarser(w, width):
                        continue
                    for c, r in table.items():
                        if newest is None or r.revision > newest.revision:
                            if overlap_fraction(c, w, center, width):
                                newest = r
        return _transfer(newest, center, width, self.replay_r209)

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
        self._boxes.setdefault(w, {})[item.box if self.moving else c] = item
        if self.grid is not None:
            self.physical_index.add(self.grid.box(c, w), item)
            self._indexed_records += 1
            return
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
        if self.grid is not None:
            # Nominal dyadic containment is not a proof for clipped boxes.
            from .domain import BoxIndex

            self.physical_index = BoxIndex(self.grid)
            for c, w, v in sorted(live.values(), key=lambda row: row[2].revision):
                self.physical_index.add(v.box if self.moving else self.grid.box(c, w), v)
            self._indexed_records = len(live)
            self._next_compaction = self.revision + max(1024, len(live))
            return 0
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
        if self.moving:
            from .world import WorldPartition

            return WorldPartition(self)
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
        if self.grid is not None:
            feature = self.grid.domain.wrap(feature)
            self.frame.local(feature)
            anchor = self._anchor(feature)
            if anchor is not None:
                return anchor
            if self.grid.domain.contains(feature):
                for box, record in reversed(self.physical_index.rows):
                    if self.moving and self.grid.periodic:
                        if self.grid.covers(box, feature):
                            return record.value
                        continue
                    if all(
                        a <= x < b or x == b and interval is not None and b == interval[1]
                        for x, a, b, interval in zip(
                            feature, box.lo, box.hi, self.grid.domain.intervals
                        )
                    ):
                        return record.value
            return default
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
        self.fixed = {}
        self.initials = {}
        self.variances = VarianceView(self)

    def center(self, point):
        point = tuple(point)
        if point not in self._centers:
            point = integer_vector(point, len(self.width))
            c = tuple(k * w for k, w in zip(point, self.width))
            grid = self.field.grid
            if grid is not None:
                c = list(c)
                for i, n in grid.axes.items():
                    if self.width[i] >= 1 << n:
                        c[i] = 0
                    elif i in grid.periodic:
                        c[i] %= grid.periodic[i]
                c = tuple(c)
            self._centers[point] = c
        return self._centers[point]

    def bounds(self, point):
        c = self.center(point)
        if self.field.grid is not None:
            box = self.field.grid.box(c, self.width)
            return box.lo, box.hi
        return tuple(
            self.field.frame.physical([x - w / 2 for x, w in zip(c, self.width)])
        ), tuple(self.field.frame.physical([x + w / 2 for x, w in zip(c, self.width)]))

    def anchor(self, point):
        f = self.field
        if f.grid is None and not f.anchors and f.anchor_at is None and f.anchor_box is None:
            return None
        point = tuple(point)
        if point not in self.fixed:
            value = self._anchor_value(point)
            if value is not None and not isfinite(value):
                raise ValueError("nonfinite anchor")
            self.fixed[point] = None if value is None else float(value)
        return self.fixed[point]

    def physical_center(self, point):
        f = self.field
        c = self.center(point)
        if f.grid is None:
            return f.frame.physical(c)
        box = f.grid.box(c, self.width)
        return f.grid.domain.wrap(box.mid) if f.grid.periodic else box.mid

    def initial_parts(self, point):
        """Read-only estimates for missing cells. Keep the two signs for audits."""
        f = self.field
        if f.anchor_decay is None:
            return 0.0, 0.0
        key = tuple(point)
        if key not in self.initials:
            domain = f.grid.domain if f.grid is not None else None
            self.initials[key] = f.anchor_decay.parts(
                self.physical_center(key), f.anchors, f.anchor_distances, domain
            )
        return self.initials[key]

    def initial(self, point, default=0.0):
        if self.field.anchor_decay is None:
            return default
        positive, negative = self.initial_parts(point)
        return positive + negative

    def _anchor_value(self, point):
        """Check the physical cell once, splitting it only at a periodic seam."""
        f = self.field
        if f.grid is None:
            center = f.frame.physical(self.center(point))
        else:
            box = f.grid.box(self.center(point), self.width)
            if not box.volume:
                return -1.0
            center = f.grid.domain.wrap(box.mid) if f.moving and f.grid.periodic else box.mid

        if f.legacy_regions or (not f.anchors and f.anchor_box is None):
            return f._anchor(center)

        # The simulator's exact failure check has priority over a goal overlap.
        if f.anchor_at is not None and (not f.negative_intersection or f.anchor_box is None):
            value = f.anchor_at(center)
            if value is not None:
                return value

        pieces = f.grid.pieces(box) if f.grid is not None else [self.bounds(point)]
        if f.anchor_box is not None:
            hits = (f.anchor_box(lo, hi) for lo, hi in pieces)
            value = min((v for v in hits if v is not None), default=None)
            if value is not None:
                return value

        for anchor in reversed(f.anchors):
            if anchor.value < 0 and not f.negative_intersection:
                hit = anchor.contains(center)
            else:
                hit = any(anchor.intersects(lo, hi) for lo, hi in pieces)
            if hit:
                return anchor.value
        return None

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
        return self._previous(point, self.center(point))

    def provenance(self, point):
        """Classify the winning record, even when its value is exactly zero."""
        row = self.lookup(point)
        if row is None:
            return "missing"
        if row.revision == 0:
            return "anchor"
        if row.box is not None:
            box = self.field.grid.box(self.center(point), self.width)
            return "local" if row.box == box else "inherited"
        if row.width == self.width and row.center == self.center(point):
            return "local"
        return "inherited"

    def covered(self, point):
        if self.field.replay_r209:
            return point in self
        return self.provenance(point) in ("anchor", "local")

    def get(self, point, default=None):
        record = self.lookup(point)
        return self.initial(point, default) if record is None else record.value

    def __contains__(self, point):
        return self.lookup(point) is not None

    def __getitem__(self, point):
        record = self.lookup(point)
        if record is None:
            raise KeyError(point)
        return record.value

    def _previous(self, point, center):
        if self.field.grid is not None:
            return self.field.physical_index.latest(self.field.grid.box(center, self.width))
        return self.field.project(center, self.width, self.field._latest(center))

    def update_region(self, point, incoming, p, variance=0.0):
        """Fuse with the same estimate used by the chain, then write this box."""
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
        box = f.grid.box(c, self.width) if f.moving else None
        item = Estimate(float(incoming), float(variance), f.revision + 1, c, self.width, box)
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
