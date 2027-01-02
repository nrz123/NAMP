"""Stationary, serially correlated velocity innovations on the held-out narrow course."""

from math import sqrt


class PersistentGust:
    rho = 0.65

    def resample_future(self, seed):
        super().resample_future(seed)
        self.wind[self.steps :] *= 3.0
        # The first innovation already has the stationary marginal variance.
        for i in range(max(1, self.steps), len(self.wind)):
            self.wind[i] = self.rho * self.wind[i - 1] + sqrt(1 - self.rho**2) * self.wind[i]
