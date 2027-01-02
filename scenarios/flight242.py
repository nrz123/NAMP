"""Look ahead along the actual feedback rollout. No future wind observations."""

from math import hypot, sqrt

from .flight241 import EntryFlight


class WarningFlight(EntryFlight):
    def nearby(self, state, steps):
        # Skip previews when even a forward projection with acceleration
        # allowance is far from all obstacles.
        if not self.posts:
            return False
        t = steps * self.dt
        return self.wall_gap(state) <= hypot(*state[6:8]) * t + 2.5 * t * t + 0.20

    def wall_gap(self, state):
        x, y = state[:2]
        return min(hypot(x - a, y - b) for a, b in self.posts) - self.post_radius

    def risk(self, states, expected, actual):
        # One velocity innovation after each command, integrated over
        # subsequent control periods. Scale with the last observed residual.
        sigma = (
            0.085
            if expected is None
            else min(
                0.255,
                max(0.085, hypot(actual[6] - expected[6], actual[7] - expected[7]) / sqrt(2)),
            )
        )

        def level(k, s):
            gap = self.wall_gap(s)
            spread = sigma * self.dt * sqrt((k - 1) * k * (2 * k - 1) / 6)
            return float(gap - spread), k, float(gap)

        return min(level(k, s) for k, s in enumerate(states, 1) if k >= 2)
