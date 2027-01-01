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

    def training_identity(self):
        return {
            **super().training_identity(),
            "task": "Flight203",
            "distances": sorted(set(TASKS.values())),
            "starts": list(TASKS),
        }
