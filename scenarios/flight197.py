"""Directed fly-through with terminal feedback only, using the R180 free body."""

from math import hypot

import numpy as np

from namp.domain import StateDomain

from .hover180 import Hover

DISTANCES = (1.2, 2.4, 3.6)
HEADINGS = np.array(((1, 0), (0, 1), (-1, 0), (0, -1)))


class Flight(Hover):
    radius = 0.45
    boundary_radius = 5.0
    # Nonterminal volume only. Physical transition labels still use event().
    state_domain = StateDomain(
        ((-5.0, 5.0), (-5.0, 5.0), (-1.0, 1.0), (-0.75, 0.75), (-0.75, 0.75), (-1.0, 1.0))
        + (None,) * 6,
        disks=((0, 1, 5.0), (3, 4, 0.75)),
    )

    def __init__(self, seed, distance):
        if distance not in DISTANCES:
            raise ValueError("unregistered distance")
        self.distance = distance
        super().__init__(seed)

    def initial(self, rng):
        self.resample_future(self.seed + 190000)
        # Each stream sees all four headings. Distances share the exact same start and wind.
        axis = HEADINGS[(self.seed // 2) % 4]
        self.goal = np.r_[self.distance * axis, 0.0]
        s = rng.uniform(-1, 1, 12) * [
            0,
            0,
            0,
            0.065,
            0.065,
            0.1,
            0.24,
            0.24,
            0.16,
            0.18,
            0.18,
            0.18,
        ]
        s[6:8] += 1.6 * axis
        return s

    def event(self, s):
        x, y, z, r, p, w = s[:6]
        if (
            x * x + y * y >= self.boundary_radius**2
            or abs(z) >= 1
            or r * r + p * p >= 0.75**2
            or abs(w) >= 1
        ):
            return -1
        dx, dy = x - self.goal[0], y - self.goal[1]
        return int(dx * dx + dy * dy + z * z <= self.radius**2)

    def anchor_distances(self, feature):
        """Distances to the goal ball and nearest failure surface in physical units."""
        if (
            type(self).event is not Flight.event
            or type(self).region_anchor is not Flight.region_anchor
        ):
            return ()
        x, y, z, r, p, w = feature[:6]
        goal = hypot(x - self.goal[0], y - self.goal[1], z) - self.radius
        failure = min(
            self.boundary_radius - hypot(x, y), 1 - abs(z), 0.75 - hypot(r, p), 1 - abs(w)
        )
        return ((max(0.0, goal), 1.0), (max(0.0, failure), -1.0))

    def region_anchor(self, feature):
        return self.event(feature) or None

    def region_anchor_box(self, lower, upper):
        """Test the position ball and safety limits without sampling the cell."""
        if (
            type(self).event is not Flight.event
            or type(self).region_anchor is not Flight.region_anchor
        ):
            return self.region_anchor((np.asarray(lower) + upper) / 2)
        if self._intersects_failure(lower, upper, self.boundary_radius):
            return -1.0
        return self.region_goal_box(lower, upper)

    def region_goal_box(self, lower, upper):
        if (
            type(self).event is not Flight.event
            or type(self).region_anchor is not Flight.region_anchor
        ):
            return None
        distance2 = sum(
            max(lower[i] - g, g - upper[i], 0.0) ** 2 for i, g in enumerate(self.goal)
        )
        return 1.0 if distance2 < self.radius**2 else None

    def score(self, s):
        return float(self.event(s))

    def waypoint_reward(self, s):
        return 0.0

    def search_context(self, s):
        v = -np.asarray(s, dtype=float)
        v[:3] += self.goal
        return v / self.scales

    def training_identity(self):
        return {
            **super().training_identity(),
            "task": "Flight197",
            "distances": list(DISTANCES),
            "radius": self.radius,
            "boundary": self.boundary_radius,
        }
