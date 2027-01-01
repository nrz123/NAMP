"""Reachability stress tests on the unchanged Flight197 rigid body."""

import numpy as np

from .flight197 import HEADINGS
from .flight197 import Flight as Directed
from .hover180 import Hover

TASKS = {
    "near": 1.2,
    "middle": 2.4,
    "forward": 3.6,
    "still": 3.6,
    "cross": 3.6,
    "reverse": 3.6,
    "farther": 4.5,
}


class Flight(Directed):
    # The control oracle is stationary. Only a real step adds the wind impulse.
    retain_calibration = True

    def __init__(self, seed, task):
        self.task = task
        self.distance = TASKS[task]
        Hover.__init__(self, seed)

    def initial(self, rng):
        s = super().initial(rng)
        axis = HEADINGS[(self.seed // 2) % 4]
        if self.task == "still":
            s[6:12] = 0.0
        elif self.task == "cross":
            s[6:8] = 1.6 * np.array([-axis[1], axis[0]]) * (-1) ** ((self.seed // 8) % 2)
            s[8] = 0.0
        elif self.task == "reverse":
            s[6:8] = -1.6 * axis
            s[8] = 0.0
        return s

    @staticmethod
    def intermediate_controls(probes):
        # The eight coupled extremes force roll, pitch and yaw together.
        # Let one tilt axis work with additional lift without cross-axis torque.
        half = [tuple(0.5 * u for u in a) for a in probes if any(a) and not a[3]]
        assisted = [(0.5, b, c, 0.0) for _, b, c, _ in probes if b or c]
        return tuple(half + assisted)

    def whole_goal(self, lower, upper):
        """The farthest point of a position box must be in the goal ball."""
        return (
            sum(
                max(abs(a - g), abs(b - g)) ** 2
                for a, b, g in zip(lower[:3], upper[:3], self.goal, strict=True)
            )
            <= self.radius**2
        )

    def path_events(self, paths):
        """Vectorized Flight197.event on physical substeps, before any grid mapping."""
        x, y, z, r, p, w = np.moveaxis(paths[..., :6], -1, 0)
        fail = (
            (x * x + y * y >= self.boundary_radius**2)
            | (abs(z) >= 1)
            | (r * r + p * p >= 0.75**2)
            | (abs(w) >= 1)
        )
        dx, dy = x - self.goal[0], y - self.goal[1]
        hit = dx * dx + dy * dy + z * z <= self.radius**2
        return np.where(fail, -1, hit.astype(np.int8))

    def training_identity(self):
        return {
            **super().training_identity(),
            "task": "Flight203",
            "distances": sorted(set(TASKS.values())),
            "starts": list(TASKS),
        }
