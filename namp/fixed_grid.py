"""A stationary hierarchy of joint cells, addressed from a moving physical state."""

from dataclasses import dataclass
from math import isfinite, prod
from random import Random

import numpy as np

from .coordinates import nearest_vertex
from .group_values import GroupField, GroupView


@dataclass(frozen=True)
class GridRules:
    """Radii use physical feature units. Index zero of widths bounds the first hop."""

    radii: tuple[float, ...]
    widths: tuple[int, ...] = (4,)
    samples: int = 4
    preference: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, "radii", tuple(self.radii))
        object.__setattr__(self, "widths", tuple(self.widths))
        if not self.radii or not all(isfinite(x) and x > 0 for x in self.radii):
            raise ValueError("one finite positive radius per feature required")
        if not self.widths or not all(
            type(x) is int and x > 0 for x in (*self.widths, self.samples)
        ):
            raise ValueError("use positive integer layer widths and face sample count")
        if not isfinite(self.preference) or self.preference < 0:
            raise ValueError("expected finite nonnegative coarsening penalty")

    def limit(self, depth):
        if depth < 1:
            raise ValueError("depth starts at the first hop")
        return self.widths[min(depth - 1, len(self.widths) - 1)]

    def direction_weights(self, exp, directions):
        # Geometric mean of inverse prospective widths on the affected axes.
        affected = directions > 0
        size = np.sum((exp + directions) * affected, axis=1) / affected.sum(axis=1)
        return np.exp2(-np.minimum(self.preference * (size - size.min()), 1000.0))


class JointView(GroupView):
    """Integer addresses on every level, including the finest. One joint bank."""

    def __init__(self, field, width):
        super().__init__(field, width)
        self.exact = False

    def center(self, point):
        # Coarse k contains fine k*w through k*w+w-1, also for negative k.
        # Its faces sit precisely on fine-cell boundaries.
        if point not in self._centers:
            self._centers[point] = tuple(
                k * w + (w - 1) / 2 for k, w in zip(point, self.width, strict=True)
            )
        return self._centers[point]


class JointField(GroupField):
    view_type = JointView

    def __init__(self, frame, *args, **kwargs):
        axes = tuple(range(len(frame.h)))
        # Use the physical overlap index; the planner never recenters this field.
        super().__init__(frame, *args, groups=(axes,), moving=True, **kwargs)

    def recenter(self, frame):
        if self.frame != frame:
            raise ValueError("joint grid is fixed for the trajectory")

    def read(self, feature, default=None):
        value = self._anchor(feature)
        if value is not None:
            return value
        local = self.frame.local(feature)
        key = self.grid.fine(nearest_vertex(local), local)
        item = self.view((0,) * self.dimension).lookup(key)
        return default if item is None else item.value


class Window:
    """One immutable search box per decision. Never snap its origin to a cell."""

    def __init__(self, planner):
        self.rules = planner.grid_rules
        self.face_design = getattr(planner, "face_design", None)
        self.draw_pairs = {}
        self.grid = planner.regions.grid
        env = planner.boundary.env
        self.origin = tuple(map(float, env.feat(env.s)))
        self.seed = (planner.c.seed, getattr(env, "seed", 0), env.steps)
        self.fine_ranges = self.grid.ranges(planner.fine_exp)
        self.periods = {
            i: self.grid.domain.intervals[i][1] - self.grid.domain.intervals[i][0]
            for i in self.grid.periodic
        }
        lengths = planner.h.copy()
        for i, period in self.periods.items():
            lengths[i] = period / self.grid.periodic[i]
        self.limits = np.zeros(planner.d, dtype=int)
        for e in range(1, planner.c.max_exp + 1):
            self.limits[lengths * (1 << e) <= np.asarray(self.rules.radii)] = e
        self.limits = np.minimum(self.limits, self.grid.caps(planner.c.max_exp))

    def contains(self, feature):
        for i, (x, origin, bound) in enumerate(
            zip(feature, self.origin, self.rules.radii, strict=True)
        ):
            delta = x - origin
            if i in self.periods:
                period = self.periods[i]
                delta = (delta + period / 2) % period - period / 2
            if abs(delta) > bound:
                return False
        return True

    def project(self, fine, exp):
        return tuple(
            0 if e >= self.grid.axes.get(i, e + 1) else x >> int(e)
            for i, (x, e) in enumerate(zip(fine, exp, strict=True))
        )

    def intervals(self, point, exp):
        out = []
        for i, (x, e) in enumerate(zip(point, exp, strict=True)):
            w = 1 << int(e)
            lo, hi = int(x) * w, (int(x) + 1) * w - 1
            if i in self.fine_ranges:
                left, right = self.fine_ranges[i]
                if e >= self.grid.axes[i]:
                    if x != 0:
                        return None
                    lo, hi = left, right
                else:
                    lo, hi = max(lo, left), min(hi, right)
            if lo > hi:
                return None
            out.append((lo, hi))
        return out

    def faces(self, point, exp, view):
        """Draw directly by mixed radix without enumerating the product of axes."""
        ranges = self.intervals(point, exp)
        if ranges is None:
            return
        shared = self.face_design(self, ranges) if self.face_design else None
        for axis, (lo, hi) in enumerate(ranges):
            for sign in (-1, 1):
                dest = list(point)
                dest[axis] += sign
                if axis in self.grid.periodic:
                    dest[axis] %= max(1, self.grid.periodic[axis] >> int(exp[axis]))
                dest = tuple(dest)
                if dest == point or self.intervals(dest, exp) is None:
                    continue
                box = self.grid.box(view.center(dest), view.width)
                if not box.volume or not self.contains(self.grid.domain.wrap(box.mid)):
                    continue
                edge = hi if sign == 1 else lo
                if shared is not None:
                    yield axis, sign, dest, shared(axis, edge)
                    continue
                face = ranges.copy()
                face[axis] = (edge, edge)
                seed = repr(
                    (self.seed, tuple(map(int, exp)), tuple(map(int, point)), axis, sign)
                )
                yield axis, sign, dest, draw_face(face, self.rules.samples, Random(seed))


def draw_face(ranges, m, rng):
    """Uniform without replacement, then repeat full random cycles on small faces."""
    count = prod(b - a + 1 for a, b in ranges)
    result = []
    while len(result) < m:
        # Sampling integer indices also works when count exceeds sys.maxsize.
        seen = set()
        take = min(m - len(result), count)
        while len(seen) < take:
            index = rng.randrange(count)
            if index in seen:
                continue
            seen.add(index)
            point = []
            for a, b in ranges:
                index, digit = divmod(index, b - a + 1)
                point.append(a + digit)
            result.append(tuple(point))
    return tuple(result)
