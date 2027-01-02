"""Common shocks for the two feedback alternatives. No execution-wind lookup."""

from math import sqrt

import numpy as np

from .flight252 import HorizonFlight


class DeadlineFlight(HorizonFlight):
    def stresses(self, state, left):
        # Antithetic sustained deviations in goal and cross-track direction.
        # Each block lasts roughly one third of the remaining horizon.
        dx, dy, _ = self.bearing(state)
        a = np.array([dx, dy, 0.0])
        b = np.array([-dy, dx, 0.0])
        blocks = (b - 0.7 * a, -a - 0.5 * b, 0.5 * b - 0.5 * a)
        noise = self.scale * sqrt(1 - self.rho**2)
        shift = np.zeros(3)
        delta = np.empty((left, 3))
        for t in range(left):
            j = 3 * t // left
            shock = blocks[j].copy()
            shock[2] = (-1) ** j / 1.7
            shift = self.rho * shift + noise * shock / sqrt(max(1, left / 3))
            delta[t] = shift
        mean = self.means(left)
        return np.stack((mean + delta, mean - delta))
