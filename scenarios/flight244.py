"""Wind probes use the current course bearing and observed prediction residual only."""

from math import hypot, sqrt

import numpy as np

from .flight243 import TimedFlight


class ConfidenceFlight(TimedFlight):
    def impulses(self, state, expected, left, batch):
        dx, dy, _ = self.error(state)
        norm = max(1e-12, hypot(dx, dy))
        sigma = (
            0.17
            if expected is None
            else min(0.255, max(0.085, hypot(*(state[6:8] - expected[6:8])) / sqrt(2)))
        )
        axis = (-dy / norm, dx / norm, 0) if not batch else (dx / norm, dy / norm, 0.6)
        wind = np.zeros((2, left, 3))
        wind[0, 0] = sigma * np.array(axis)
        wind[1, 0] = -wind[0, 0]
        return wind

    def further_shocks(self, step, left, batch):
        # Same distribution and antithetic order as the first four, disjoint seeds.
        return self.shocks(step + 1000 * batch, left)
