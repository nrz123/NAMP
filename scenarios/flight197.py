"""Directed fly-through with terminal feedback only, using the R180 free body."""

import numpy as np

from .hover180 import Hover

DISTANCES = (1.2, 2.4, 3.6)
HEADINGS = np.array(((1, 0), (0, 1), (-1, 0), (0, -1)))


class Flight(Hover):
    radius = 0.45
    boundary_radius = 5.0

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

    def region_anchor(self, feature):
        return self.event(feature) or None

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
