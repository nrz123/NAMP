"""Causal velocity residuals and common three-step stress sequences."""

from math import hypot, sqrt

import numpy as np

from .flight244 import ConfidenceFlight


class RecoveryFlight(ConfidenceFlight):
    def __init__(self, env):
        super().__init__(env)
        self.energy = 0.17**2
        self.n = 1

    def observe(self, actual, expected):
        if expected is not None:
            v = actual[6:9] - expected[6:9]
            self.energy += (v[0] ** 2 + v[1] ** 2 + (1.7 * v[2]) ** 2) / 3
            self.n += 1
        self.scale = min(0.255, max(0.085, sqrt(self.energy / self.n)))

    def sequence(self, state, left):
        # Both routes see the same signed triple. No access to the execution wind.
        dx, dy, _ = self.error(state)
        norm = max(1e-12, hypot(dx, dy))
        a = np.array([dx, dy, 0]) / norm
        b = np.array([-dy, dx, 0]) / norm
        w = np.zeros((2, left, 3))
        w[0, :3] = self.scale * np.array([b, a + 0.6 * b, b - 0.5 * a])
        w[0, :3, 2] = self.scale * np.array([0.6, -0.6, 0.6])
        w[1] = -w[0]
        return w
