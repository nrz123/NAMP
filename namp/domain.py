"""Finite chart geometry. Terminal events stay on their original transition edges."""

from dataclasses import dataclass
from functools import lru_cache
from math import asin, ceil, floor, isfinite, log2, prod, sqrt

import numpy as np

from .regions import Estimate, _coarser


@dataclass(frozen=True)
class StateDomain:
    """One interval or None per axis, optional disjoint origin-centered disk constraints.

    Periodic axes use a seam at the lower end. The simulation owns terminal events.
    """

    intervals: tuple
    disks: tuple = ()
    periodic: tuple = ()

    def __post_init__(self):
        if not self.intervals:
            raise ValueError("empty state domain")
        for interval in self.intervals:
            if interval is not None:
                a, b = interval
                if not (isfinite(a) and isfinite(b) and a < b):
                    raise ValueError("invalid bounded interval")
        used = set()
        for i in self.periodic:
            if i in used or not 0 <= i < len(self.intervals) or self.intervals[i] is None:
                raise ValueError("invalid periodic axis")
            used.add(i)
        for i, j, r in self.disks:
            if not (
                isfinite(r)
                and r > 0
                and i != j
                and 0 <= min(i, j)
                and max(i, j) < len(self.intervals)
            ) or used.intersection((i, j)):
                raise ValueError("invalid or overlapping disks")
            if any(self.intervals[k] != (-r, r) for k in (i, j)):
                raise ValueError("disk axes require their bounding intervals")
            used.update((i, j))

    def wrap(self, point):
        if not self.periodic:
            return point
        x = list(point)
        for i in self.periodic:
            a, b = self.intervals[i]
            x[i] = a + (x[i] - a) % (b - a)
        return tuple(x)

    def contains(self, point):
        return all(
            v is None or v[0] <= x <= v[1] for v, x in zip(self.intervals, point, strict=True)
        ) and all(point[i] ** 2 + point[j] ** 2 <= r * r for i, j, r in self.disks)


@lru_cache(maxsize=16384)
def disk_area(x0, x1, y0, y1, r):
    """Exact integral over a rectangle clipped to a disk (up to rounding)."""
    if x0 >= x1 or y0 >= y1 or max(x0, -x1, 0) ** 2 + max(y0, -y1, 0) ** 2 >= r * r:
        return 0.0
    full = (x1 - x0) * (y1 - y0)
    if max(-x0, x1) ** 2 + max(-y0, y1) ** 2 <= r * r:
        return full

    def integral(x):
        return 0.5 * (x * sqrt(max(0.0, r * r - x * x)) + r * r * asin(min(1.0, x / r)))

    def quadrant(x, y):
        a, b = min(abs(x), r), min(abs(y), r)
        cut = min(a, sqrt(max(0.0, r * r - b * b)))
        area = cut * b + (integral(a) - integral(cut))
        return -area if x * y < 0 else area

    return min(
        full,
        max(0.0, quadrant(x1, y1) - quadrant(x0, y1) - quadrant(x1, y0) + quadrant(x0, y0)),
    )


class Grid:
    """Keep the original lattice until a whole finite axis becomes a single bin."""

    def __init__(self, frame, domain):
        self.frame = frame
        self.domain = domain
        if len(domain.intervals) != len(frame.h):
            raise ValueError("state domain dimension mismatch")
        self.axes = {}
        self.periodic = {}
        for i, bounds in enumerate(domain.intervals):
            if bounds is None:
                continue
            a, b = bounds
            h = float(frame.h[i])
            n = max(0, ceil(log2((b - a) / h)))
            if i in domain.periodic:
                self.periodic[i] = 1 << n
            else:
                while n > 0 and h * (1 << (n - 1)) >= b - a:
                    n -= 1
                if h * (1 << n) < b - a:
                    n += 1
            self.axes[i] = n
        self.limits = {}
        self._ranges = {}
        self._boxes = {}
        self.plain = tuple(
            i for i in range(len(frame.h)) if all(i not in (a, b) for a, b, r in domain.disks)
        )

    def caps(self, maximum):
        if maximum not in self.limits:
            self.limits[maximum] = np.array(
                [min(maximum, self.axes.get(i, maximum)) for i in range(len(self.frame.h))]
            )
        return self.limits[maximum]

    def ranges(self, exp):
        key = tuple(exp)
        if key not in self._ranges:
            out = {}
            for i, n in self.axes.items():
                a, b = self.domain.intervals[i]
                w = 1 << int(key[i])
                if key[i] >= n:
                    out[i] = (0, 0)
                elif i in self.periodic:
                    out[i] = (0, self.periodic[i] // w - 1)
                else:
                    o, h = self.frame.origin[i], self.frame.h[i] * w
                    out[i] = (floor((a - o) / h + 0.5), ceil((b - o) / h + 0.5) - 1)
            self._ranges[key] = out
        return self._ranges[key]

    def fine(self, point, local):
        p = list(point)
        for i, (left, right) in self.ranges((0,) * len(point)).items():
            if i in self.periodic:
                a, b = self.domain.intervals[i]
                x = self.frame.origin[i] + self.frame.h[i] * local[i]
                p[i] = floor((x - a) / (b - a) * self.periodic[i]) % self.periodic[i]
            else:
                p[i] = min(right, max(left, p[i]))
        return tuple(p)

    def project(self, points, mapped, old, new):
        """Apply to both origins and destinations, before computing deltas."""
        for i, (left, right) in self.ranges(new).items():
            if left == right:
                mapped[:, i] = left
            elif i in self.periodic:
                mapped[:, i] = (points[:, i] // (1 << int(new[i] - old[i]))) % (right + 1)
            elif new[i] != old[i]:
                mapped[:, i] = np.clip(mapped[:, i], left, right)
        return mapped

    def neighbors(self, points, target, exp):
        """Images of donors closest to the interpolation target on cyclic axes."""
        spans = {i: max(1, count >> int(exp[i])) for i, count in self.periodic.items()}
        out = []
        for point in points:
            row = list(point)
            for i, n in spans.items():
                row[i] = target[i] + (row[i] - target[i] + n // 2) % n - n // 2
            out.append(tuple(row))
        return out

    def wrap_law(self, law, target, exp):
        """A translated increment may cross the seam even if its donor did not."""
        out = {}
        for (label, h), mass in law.items():
            if label[0] == "delta":
                delta = list(label[1])
                for i, count in self.periodic.items():
                    n = max(1, count >> int(exp[i]))
                    delta[i] = (target[i] + delta[i]) % n - target[i]
                label = ("delta", tuple(delta), *label[2:])
            out[label, h] = out.get((label, h), 0.0) + mass
        return out

    def box(self, c, w):
        key = c, w
        if key not in self._boxes:
            lo = []
            hi = []
            for i, (x, s, h, o, interval) in enumerate(
                zip(c, w, self.frame.h, self.frame.origin, self.domain.intervals, strict=True)
            ):
                if interval is None:
                    left, right = o + (x - s / 2) * h, o + (x + s / 2) * h
                elif s >= 1 << self.axes[i]:
                    left, right = interval
                elif i in self.periodic:
                    a, b = interval
                    step = (b - a) / self.periodic[i]
                    left, right = a + x * step, a + (x + s) * step
                else:
                    a, b = interval
                    left, right = max(a, o + (x - s / 2) * h), min(b, o + (x + s / 2) * h)
                lo.append(float(left))
                hi.append(float(right))
            mids = tuple((a + b) / 2 for a, b in zip(lo, hi))
            self._boxes[key] = Box(tuple(lo), tuple(hi), mids, self.volume(lo, hi), w)
        return self._boxes[key]

    def volume(self, lo, hi):
        v = prod(max(0.0, hi[i] - lo[i]) for i in self.plain)
        for i, j, r in self.domain.disks:
            v *= disk_area(lo[i], hi[i], lo[j], hi[j], r)
        return v

    def fraction(self, src, dst):
        if not src.volume or not dst.volume:
            return 0.0
        lower = list(map(max, src.lo, dst.lo))
        upper = list(map(min, src.hi, dst.hi))
        return min(1.0, self.volume(lower, upper) / src.volume)

    def inherit(self, src, dst, record):
        if not _coarser(src.width, dst.width):
            return record if src.contains(dst.mid) else None
        ratio = self.fraction(src, dst)
        if not ratio:
            return None
        return Estimate(
            record.value * ratio,
            record.variance * ratio**2,
            record.revision,
            record.center,
            record.width,
        )


@dataclass(frozen=True, slots=True)
class Box:
    lo: tuple
    hi: tuple
    mid: tuple
    volume: float
    width: tuple

    def contains(self, x):
        return all(a <= v < b for a, v, b in zip(self.lo, x, self.hi, strict=True))


class BoxIndex:
    """Packed candidate masks for forward and reverse physical region queries."""

    def __init__(self, grid):
        self.grid = grid
        self.axes = [{} for _ in grid.frame.h]
        self.rows = []

    def add(self, box, payload):
        bit = 1 << len(self.rows)
        self.rows.append((box, payload))
        for axis, a, b in zip(self.axes, box.lo, box.hi):
            axis[a, b] = axis.get((a, b), 0) | bit

    def matches(self, box):
        mask = -1
        for axis, a, b in zip(self.axes, box.lo, box.hi):
            bits = 0
            for (left, right), column in axis.items():
                if a < right and left < b:
                    bits |= column
            mask &= bits
            if not mask:
                return
        while mask:
            i = mask.bit_length() - 1
            yield self.rows[i]
            mask ^= 1 << i

    def latest(self, box):
        for src, record in self.matches(box):
            v = self.grid.inherit(src, box, record)
            if v is not None:
                return v
        return None
