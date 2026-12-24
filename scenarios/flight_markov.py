"""Factor the nominal Flight203 model before generating physical successors."""

import numpy as np

from namp.markov import Blocks, MotionKernel
from scenarios.flight221 import FlightMotion
from scenarios.hover180 import Hover


class FlightDriver:
    def __init__(self, sim):
        self.sim = sim
        env = sim.env
        self.dt = float(env.model.opt.timestep)
        if env.xml != Hover.xml or env.model.nbody != 2 or env.model.body_mass[1] != 1:
            raise ValueError(
                "requires the unmodified free body with a central unit thrust axis"
            )

    def metered(self, states, controls, stats, **kwargs):
        result = self.sim.env.predict_many(states, controls, **kwargs)
        n = len(controls)
        stats["oracle_samples"] += n
        if n > 1:
            stats["batch_launches"] += 1
            stats["batch_queries"] += n
        return result

    def evaluate(self, r, v, controls, stats):
        # Canonical X=0. Neither V nor thrust exerts torque. Retain the
        # original V path at no extra sample cost for this one (V,R,a).
        n = len(controls)
        states = np.zeros((n, 12))
        states[:, 3:6], states[:, 6:9], states[:, 9:] = r[:3], v, r[3:]
        q = np.empty((n, self.sim.env.substeps, 4))
        dx = np.empty((self.sim.env.substeps, n, 3))
        end = self.metered(states, controls, stats, rotation_path=q, position_steps=dx)
        return [
            ((tuple(y[3:6] + y[9:]), path), (tuple(y[6:9]), steps))
            for y, path, steps in zip(end.tolist(), q, dx.swapaxes(0, 1), strict=True)
        ]

    def impulses(self, q, thrust):
        w, i, j, k = q.transpose(2, 0, 1)
        # World coordinates of the body z axis at the start of each substep.
        axes = np.stack(
            (2 * (i * k + w * j), 2 * (j * k - w * i), w * w - i * i - j * j + k * k),
            axis=-1,
        )
        force = (9.81 + 4 * thrust)[:, None, None] * axes
        return self.dt * (force + self.sim.env.model.opt.gravity)


class GroupedMotion(FlightMotion):
    def __init__(self, sim):
        super().__init__(sim)
        self.kernel = MotionKernel(FlightDriver(sim))
        self.endpoints = {}

    def predict(self, source, actions, stats):
        if not len(actions):
            return []
        sim = self.sim
        state = source if isinstance(source, Blocks) else Blocks.split(sim.node(source))
        controls = [tuple(a) for a in actions]
        outcomes = self.kernel.successors(state, controls, stats)
        y = np.asarray([t.point() for t in outcomes])
        # MuJoCo cancels velocity terms in finite precision. Verify any
        # rounding-sensitive geometry and possible exact self-loops directly.
        original = sim.state(source)
        mask = self.sensitive(y) | (np.max(np.abs(y - original), axis=1) < 1e-12)
        n = int(mask.sum())
        if n:
            y[mask] = self.kernel.scene.metered(
                np.broadcast_to(original, (n, 12)), np.asarray(controls)[mask], stats
            )
            for j in np.flatnonzero(mask):
                outcomes[j] = Blocks.split(tuple(y[j].tolist()))
        stats["group_rechecks"] += n
        if sim.deferred_type is Blocks:
            stats["deferred_witnesses"] += len(outcomes)
            return outcomes
        handles = [sim.register(row) for row in y]
        self.endpoints.update(zip(handles, outcomes, strict=True))
        return handles
