"""Flight203 forecast law and spatial cues. No access to future execution wind."""

import numpy as np

from .flight251 import ChanceFlight


class HorizonFlight(ChanceFlight):
    def means(self, left):
        drift = self.previous if self.rho else np.zeros(3)
        return self.rho ** np.arange(1, left + 1)[:, None] * drift

    def progress(self, origin, graph, point, window):
        # Only reward progress already attained by the near edge of a cell.
        dx, dy, _ = self.bearing(origin)
        result = 0.0
        for i, d in enumerate((dx, dy)):
            lo, hi, _ = window._bounds(i, point[i], graph.regions.width[i])
            result += max(0.0, min((lo - origin[i]) * d, (hi - origin[i]) * d))
        return result


class Calm:
    def resample_future(self, seed):
        super().resample_future(seed)
        self.wind[self.steps :] = 0.0
