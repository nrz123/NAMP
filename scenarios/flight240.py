"""Flight-specific projection, wind model and forward progress for R240."""

import numpy as np

from .flight_guidance import LocalClearance


class DistantFlight(LocalClearance):
    def forward(self, x, boxes):
        """Conservative forward distance to the near plane of each box."""
        delta = np.asarray(self.goal[:2]) - x[:2]
        distance = np.linalg.norm(delta)
        if not boxes or distance < 1e-8:
            return []
        axis = delta / distance
        cross = np.array([-axis[1], axis[0]])
        threshold = max(0.60, 2 * self.dt * (x[6:8] @ axis) + 0.05)
        out = []
        for box in boxes:
            near = (np.where(axis >= 0, box.lo[:2], box.hi[:2]) - x[:2]) @ axis
            if not threshold <= near <= distance:
                continue
            center = np.array(box.mid[:3]) - x[:3]
            miss = np.hypot(center[:2] @ cross, center[2])
            out.append((box, float(near), float(near - 0.6 * miss)))
        return out

    def approach(self, states, target, h, left):
        # Extrapolation is used for ranking only. It cannot provide a witness.
        x = np.asarray(states)
        dt = self.dt * np.arange(1, min(7, left) - 1)
        pos = x[:, None, :3] + dt[None, :, None] * x[:, None, 6:9]

        def miss(y, axes):
            lo, hi = np.asarray(target.lo)[axes], np.asarray(target.hi)[axes]
            return np.linalg.norm(np.maximum(0, np.maximum(lo - y, y - hi)) / h[axes], axis=-1)

        return miss(pos, slice(3)).min(axis=1) + 0.25 * miss(x[:, 6:9], slice(6, 9))

    @staticmethod
    def shocks(step, length):
        """Two antithetic pairs, independent of the recorded wind and scene."""
        rng = np.random.default_rng(764012 + step)
        w = rng.normal(0, (0.17, 0.17, 0.10), (2, 16, 3))[:, :length]
        return np.concatenate((w, -w))

    @staticmethod
    def kick(states, wind):
        states[:, 6:9] += wind
