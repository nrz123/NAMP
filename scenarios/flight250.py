"""Estimate serial dependence from velocity residuals available before the decision."""

from math import ceil

import numpy as np

from .flight248 import PassageFlight
from .flight_courses import CourseMixin


class DriftFlight(PassageFlight):
    def __init__(self, env):
        super().__init__(env)
        self.previous = None
        self.cross = self.squares = self.rho = 0.0

    def observe(self, actual, expected):
        super().observe(actual, expected)
        if expected is None:
            self.previous = None
            self.rho = 0.0
            return
        kick = actual[6:9] - expected[6:9]
        if self.previous is not None:
            q = self.previous
            self.cross = 0.9 * self.cross + float(q @ kick)
            self.squares = 0.9 * self.squares + float(q @ q)
            self.rho = min(0.75, max(0.0, self.cross / (self.squares + 0.2)))
        self.previous = kick

    def lateral_offset(self, dx, dy, t):
        if not self.rho:
            return 0.0
        # The next impulse acts at the end of one interval. The current
        # velocity already includes all previously observed impulses.
        lateral = dx * self.previous[1] - dy * self.previous[0]
        return float(lateral) * sum(
            (t - i * self.dt) * self.rho**i for i in range(1, ceil(t / self.dt))
        )

    def sequence(self, state, left):
        draws = super().sequence(state, left)
        if self.rho:
            draws += self.rho ** np.arange(1, left + 1)[:, None] * self.previous
        return draws

    def geometry(self, x):
        dx, dy, d = self.bearing(x)
        ahead = []
        for u, v in self.posts:
            a, b = u - x[0], v - x[1]
            along = dx * a + dy * b
            if 0 < along < d and abs(dx * b - dy * a) < self.post_radius + 1.1:
                ahead.append(along)
        spread = max(ahead) - min(ahead) if ahead else 0
        return float(d), float(spread)


class DistantCourse(CourseMixin):
    def initial(self, rng):
        self.distance = 4.5
        return super().initial(rng)


class LongGates(DistantCourse):
    post_radius = 0.40
    layout = ((1.75, -0.16), (1.75, 1.05), (3.15, -0.74), (3.15, 0.54))


class LongWeave(DistantCourse):
    post_radius = 0.40
    layout = ((1.52, -0.24), (2.68, 0.32), (3.52, -0.62))
