"""Lateral steering proposals from observed motion and the local obstacle section."""

from math import hypot, sqrt, tanh

from .flight245 import RecoveryFlight


class PassageFlight(RecoveryFlight):
    def bearing(self, x):
        dx, dy, _ = self.error(x)
        norm = max(hypot(dx, dy), 1.0e-9)
        return dx / norm, dy / norm, norm

    def lateral_offset(self, dx, dy, t):
        return 0.0

    def section(self, x, left):
        """One projected cross section is a proposal, never a proof of passage."""
        dx, dy, d = self.bearing(x)
        r = self.post_radius
        if not self.posts or left < 2:
            return None
        centers = [
            ((u - x[0]) * dx + (v - x[1]) * dy, (v - x[1]) * dx - (u - x[0]) * dy)
            for u, v in self.posts
        ]
        ahead = [s for s, y in centers if -0.05 < s < d and abs(y) < r + 1.1]
        if not ahead:
            return None
        s = min(ahead)
        # Intersect inflated disks with a plane normal to the current goal bearing.
        # The inflation only affects target selection. Physical trajectories use
        # the original obstacles and the complete attitude and velocity state.
        intervals = []
        for a, b in centers:
            w = (r + 0.035) ** 2 - (a - s) ** 2
            if w > 0:
                intervals.append((b - sqrt(w), b + sqrt(w)))
        merged = []
        for lo, hi in sorted(intervals):
            if merged and merged[-1][1] >= lo:
                merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
            else:
                merged.append((lo, hi))
        speed = dx * x[6] + dy * x[7]
        lateral = dx * x[7] - dy * x[6]
        t = max(2 * self.dt, min(left * self.dt, s / max(0.4, speed, d / (left * self.dt))))
        lag = self.dt
        drift = t * lateral - 9.81 * (x[3] * dx + x[4] * dy) * lag * (t - lag / 2)
        drift += self.lateral_offset(dx, dy, t)
        candidates = [merged[0][0] - 0.21, merged[-1][1] + 0.21]
        for (_, a), (b, _) in zip(merged, merged[1:]):
            candidates.append(
                max(a + min(0.21, (b - a) / 2), min(b - min(0.21, (b - a) / 2), 0.0))
            )
        target = min(candidates, key=lambda y: abs(y - drift) + 0.35 * abs(y))
        gap = min(hypot(a - s, b - drift) - r for a, b in centers)
        need = 2 * (target - drift) / max((t - lag) ** 2, 0.09)
        ax, ay, _ = self.acceleration(x, max(1, left - 2))
        side = (need + dy * ax - dx * ay) / 3.6
        return [float(s), float(t), float(gap), float(max(-1.85, min(1.85, side)))]

    def direction(self, x, boxes, risk):
        """Signed lateral preference from the most recent coarse region values."""
        dx, dy, _ = self.bearing(x)
        data = []
        for b, v in boxes.items():
            a, c = b.mid[0] - x[0], b.mid[1] - x[1]
            if a * dx + c * dy >= -0.3:
                data.append(
                    (float(v.value - risk * sqrt(v.variance)), tanh((c * dx - a * dy) / 0.4))
                )
        if not data:
            return 0.0
        mean = sum(v for v, _ in data) / len(data)
        return sum(tanh((v - mean) / 0.05) * y for v, y in data) / len(data)
