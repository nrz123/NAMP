"""One-step delay in lateral control makes the next two positions urgent."""

from .flight242 import WarningFlight


class TimedFlight(WarningFlight):
    def urgent(self, state):
        """Ballistic proximity only schedules search. Never used to certify a path."""
        if not self.posts:
            return False
        for k in (1, 2):
            xy = state[:2] + k * self.dt * state[6:8]
            if self.wall_gap(xy) <= 0.12:
                return True
        return False
