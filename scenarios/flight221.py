"""R221 free flight only. Factor one-step motion, never the joint planning state."""

import numpy as np

from namp.recursive import RecursiveUpdates
from scenarios.flight203 import Flight


class FlightMotion:
    """Decision-local donor batches indexed by rotation, angular rate and controls.

    No contact or velocity-dependent force. At constant initial velocity offset d,
    the position offset increases by dt*d in each integration substep. The
    angular state is identical. Recover labels and witnesses in the caller.
    """

    def __init__(self, sim):
        if not isinstance(sim.env, Flight) or sim.validate_translation((0, 1, 2)) != (0, 1, 2):
            raise ValueError("requires the free-flight scene")
        self.sim = sim
        self.bank = {}
        self.dt = float(sim.env.model.opt.timestep)
        self.indices = [0, 1, 2, 6, 7, 8]
        self.h = np.asarray(sim.frame.h)[self.indices]
        self.origin = np.asarray(sim.frame.origin)[self.indices]

    def sensitive(self, y):
        # Guard the decisions affected by floating point cancellation. Angular
        # components are copied directly. The safety margin is in physical units.
        pos = y[:, :3]
        env = self.sim.env
        local = (y[:, self.indices] - self.origin) / self.h
        face = np.abs(local - np.floor(local) - 0.5) * self.h
        return (
            (np.min(face, axis=1) < 1e-10)
            | (np.abs(np.sum((pos - env.goal) ** 2, axis=1) - env.radius**2) < 1e-9)
            | (np.abs(np.sum(pos[:, :2] ** 2, axis=1) - env.boundary_radius**2) < 1e-9)
            | (np.abs(np.abs(pos[:, 2]) - 1) < 1e-10)
        )

    def predict(self, source, actions, stats):
        sim = self.sim
        x = sim._states[source]
        key = (x[3:6].tobytes(), x[9:12].tobytes(), tuple(actions))
        n = len(actions)
        item = self.bank.get(key)
        if item is None:
            y, steps = sim.env.predict_translations(
                np.broadcast_to(x, (n, 12)), np.asarray(actions), (0, 1, 2)
            )
            self.bank[key] = (x[6:9].copy(), y, steps)
            fresh = n
        else:
            v, donor, steps = item
            y = donor.copy()
            y[:, :3] = x[:3]
            dv = x[6:9] - v
            fresh = 0
            if dv.any():
                for step in steps + self.dt * dv:
                    y[:, :3] += step
                y[:, 6:9] += dv
                mask = self.sensitive(y)
                fresh = int(mask.sum())
                if fresh:
                    y[mask] = sim.env.predict_many(
                        np.broadcast_to(x, (fresh, 12)), np.asarray(actions)[mask]
                    )
                stats["velocity_rechecks"] += fresh
                stats["velocity_hits"] += n - fresh
            else:
                for step in steps:
                    y[:, :3] += step
            stats["translated_predictions"] += n - fresh
        stats["oracle_samples"] += fresh
        if fresh > 1:
            stats["batch_launches"] += 1
            stats["batch_queries"] += fresh
        return [sim.register(row) for row in y]


class SplitUpdates(RecursiveUpdates):
    def predict(self, planner, source, actions):
        if self.coarse_started and self.motion is None:
            self.motion = FlightMotion(planner.boundary)
        super().predict(planner, source, actions)
