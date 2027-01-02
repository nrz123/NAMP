"""A conditional velocity law at the control boundary of Flight203."""

from math import sqrt

import numpy as np

from .flight250 import DriftFlight


class ChanceFlight(DriftFlight):
    def quadrature(self):
        # Mean and covariance of the next innovation. The last observed kick
        # is already in the state. Flight203 adds the next kick after integration.
        mean = self.rho * self.previous if self.rho else np.zeros(3)
        sigma = self.scale * sqrt(1 - self.rho**2)
        axes = 2 * sigma * np.diag([1.0, 1.0, 1 / 1.7])
        return mean + np.vstack((np.zeros(3), axes, -axes)), (0.25,) + (0.125,) * 6

    def paired_wind(self, state, left, late):
        # Probe both sides of one plausible disturbance. Only the initial
        # innovation is random in this diagnostic, followed by its AR mean.
        dx, dy, _ = self.bearing(state)
        axis = np.array([dx, dy, 0.0] if late else [-dy, dx, 0.0])
        mean = self.rho * self.previous if self.rho else np.zeros(3)
        deviation = 1.5 * self.scale * sqrt(1 - self.rho**2) * axis
        return (
            np.stack((mean + deviation, mean - deviation))[:, None, :]
            * self.rho ** np.arange(left)[None, :, None]
        )
