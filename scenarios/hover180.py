"""六自由度刚体抗扰悬停。位置为相对悬停点的偏移，无地面或接触。"""

from itertools import product
from math import atan2, cos, sin, sqrt

import mujoco as mj
import numpy as np
from mujoco import rollout

from .navigation import Navigation


def representatives():
    axes = np.eye(4)
    return (
        [[0.0] * 4]
        + [list(sign * a) for a in axes for sign in (-1, 1)]
        + [[1.0, *x] for x in product((-1.0, 1.0), repeat=3)]
    )


class Hover(Navigation):
    regional_engine = "direct"
    translation_axes = (0, 1, 2)  # Free body, uniform gravity and no contact.
    actions = representatives()
    limit = 16
    substeps = 6
    xml = """
    <mujoco>
    <option timestep="0.025" gravity="0 0 -9.81" integrator="implicitfast"/>
    <worldbody><body>
      <freejoint/>
      <inertial pos="0 0 0" mass="1" diaginertia="0.018 0.018 0.032"/>
      <site name="hub" pos="0 0 0"/>
    </body></worldbody>
    <actuator>
      <motor site="hub" gear="0 0 1 0 0 0"/>
      <motor site="hub" gear="0 0 0 1 0 0"/>
      <motor site="hub" gear="0 0 0 0 1 0"/>
      <motor site="hub" gear="0 0 0 0 0 1"/>
    </actuator>
    </mujoco>"""
    # 三维位置、旋转向量、世界系速度及机体系角速度。
    scales = np.array([1.5, 1.5, 1.0, 0.75, 0.75, 1.0, 2.0, 2.0, 1.5, 3.0, 3.0, 3.0])

    def initial(self, rng):
        x = rng.uniform(-1, 1, 12) * [
            0.4,
            0.4,
            0.32,
            0.18,
            0.18,
            0.3,
            1.25,
            1.25,
            0.85,
            0.7,
            0.7,
            0.7,
        ]
        self.resample_future(self.seed + 190000)
        return x

    def resample_future(self, seed):
        rng = np.random.default_rng(seed)
        if not hasattr(self, "wind"):
            self.wind = np.zeros((self.limit, 3))
        self.wind[self.steps :] = rng.normal(
            0, [0.085, 0.085, 0.05], (self.limit - self.steps, 3)
        )

    def step(self, action):
        super().step(action)
        self.s[6:9] += self.wind[self.steps - 1]
        return self.s.copy()

    def transition(self, s, a):
        x, y, z, r, p, w, vx, vy, vz, dr, dp, dw = s
        n = sqrt(r * r + p * p + w * w)
        f = sin(n / 2) / n if n else 0.5
        u, b, c, d = a
        control = (
            9.81 + 4 * u,
            0.018 * (48 * (0.5 * b - r) - 9 * dr),
            0.018 * (48 * (0.5 * c - p) - 9 * dp),
            0.032 * (26 * (0.7 * d - w) - 7 * dw),
        )
        q, v = self.integrate(
            (x, y, z, cos(n / 2), r * f, p * f, w * f), (vx, vy, vz, dr, dp, dw), control
        )
        n = sqrt(q[4] ** 2 + q[5] ** 2 + q[6] ** 2)
        f = 2 * atan2(n, q[3]) / n if n else 2.0
        return (*q[:3], q[4] * f, q[5] * f, q[6] * f, *v)

    def predict_translations(self, states, actions, axes):
        # Use the regular metered oracle. Replay six additions in order because
        # a single net displacement can change the side of a quantization face.
        steps = np.empty((self.substeps, len(actions), 3))
        out = self.predict_many(states, actions, position_steps=steps)
        if axes != (0, 1, 2):
            steps = steps[:, :, axes]
        return out, steps

    def predict_paths(self, states, actions, axes):
        """Return physical substeps and position increments from one metered rollout."""
        path = np.empty((len(states), self.substeps, 12))
        steps = np.empty((self.substeps, len(states), 3))
        self.predict_many(states, actions, state_path=path, position_steps=steps)
        return path, steps if axes == (0, 1, 2) else steps[:, :, axes]

    def predict_many(
        self, states, actions, *, position_steps=None, rotation_path=None, state_path=None
    ):
        """One independent physical step per pair. Real wind and steps are untouched."""
        x, u = np.asarray(states, dtype=float), np.asarray(actions, dtype=float)
        n = len(x)
        if x.shape != (n, 12) or u.shape != (n, 4):
            raise ValueError("expected paired (N,12) states and (N,4) actions")
        if not n:
            return x.copy()
        if not np.isfinite(x).all() or not np.isfinite(u).all():
            raise ValueError("nonfinite rollout input")
        self.calls += n
        # The free body state is time, position, quaternion, linear/angular rates.
        initial = np.zeros((n, 14))
        initial[:, 1:4] = x[:, :3]
        initial[:, 8:] = x[:, 6:]
        r, p, w = x[:, 3:6].T
        length = np.sqrt(r * r + p * p + w * w)
        f = np.divide(
            np.fromiter(map(sin, length / 2), float, n),
            length,
            out=np.full_like(length, 0.5),
            where=length != 0,
        )
        initial[:, 4] = np.fromiter(map(cos, length / 2), float, n)
        initial[:, 5:8] = x[:, 3:6] * f[:, None]
        ctrl = np.empty((n, 4))
        ctrl[:, 0] = 9.81 + 4 * u[:, 0]
        ctrl[:, 1:3] = 0.018 * (48 * (0.5 * u[:, 1:3] - x[:, 3:5]) - 9 * x[:, 9:11])
        ctrl[:, 3] = 0.032 * (26 * (0.7 * u[:, 3] - w) - 7 * x[:, 11])
        trajectory = rollout.rollout(
            self.model, self.data, initial, control=ctrl[:, None, :], nstep=self.substeps
        )[0]
        if rotation_path is not None:
            # The body force at substep j uses the orientation BEFORE that step.
            rotation_path[:, 0] = initial[:, 4:8]
            rotation_path[:, 1:] = trajectory[:, :-1, 4:8]
        if position_steps is not None:
            np.multiply(
                trajectory[:, :, 8:11].swapaxes(0, 1),
                self.model.opt.timestep,
                out=position_steps,
            )
        if state_path is not None:
            state_path[:] = self._decode(trajectory.reshape(-1, 14)).reshape(
                n, self.substeps, 12
            )
            return state_path[:, -1].copy()
        return self._decode(trajectory[:, -1])

    @staticmethod
    def _decode(y):
        n = len(y)
        result = np.empty((n, 12))
        result[:, :3] = y[:, 1:4]
        r, p, w = y[:, 5:8].T
        length = np.sqrt(r * r + p * p + w * w)
        f = np.divide(
            2 * np.fromiter(map(atan2, length, y[:, 4]), float, n),
            length,
            out=np.full_like(length, 2.0),
            where=length != 0,
        )
        result[:, 3:6] = y[:, 5:8] * f[:, None]
        result[:, 6:] = y[:, 8:]
        return result

    def event(self, s):
        x, y, z, r, p, w = s[:6]
        return -int(
            x * x + y * y >= 2.25 or abs(z) >= 1 or r * r + p * p >= 0.75**2 or abs(w) >= 1.0
        )

    def region_anchor(self, feature):
        # The same fixed physical failure region applies on every scale.
        return -1.0 if self.event(feature) else None

    @staticmethod
    def _intersects_failure(lower, upper, radius):
        # Supremum on a box. Equality alone is a zero-volume contact.
        x, y, z, r, p, w = (max(-lower[i], upper[i]) for i in range(6))
        return x * x + y * y > radius**2 or z > 1 or r * r + p * p > 0.75**2 or w > 1

    def region_anchor_box(self, lower, upper):
        if (
            type(self).event is not Hover.event
            or type(self).region_anchor is not Hover.region_anchor
        ):
            return self.region_anchor((np.asarray(lower) + upper) / 2)
        return -1.0 if self._intersects_failure(lower, upper, 1.5) else None

    def region_anchor_many(self, features):
        """One anchor mask per row. Preserve alternate scalar event definitions."""
        if (
            type(self).event is not Hover.event
            or type(self).region_anchor is not Hover.region_anchor
        ):
            return [self.region_anchor(x) for x in features]
        x, y, z, r, p, w = features[:, :6].T
        failed = (
            (x * x + y * y >= 2.25)
            | (np.abs(z) >= 1)
            | (r * r + p * p >= 0.75**2)
            | (np.abs(w) >= 1.0)
        )
        result = np.full(len(features), None, dtype=object)
        result[failed] = -1.0
        return result.tolist()

    def score(self, s):
        if self.event(s):
            return -1.0
        x, y, z, r, p, w, vx, vy, vz, dr, dp, dw = s
        cost = (
            (x * x + y * y) / 2.25
            + z * z
            + 0.35 * (r * r + p * p)
            + 0.18 * w * w
            + 0.16 * (vx * vx + vy * vy + vz * vz)
            + 0.01 * (dr * dr + dp * dp + dw * dw)
        )
        return max(-1.0, 1.0 - cost)

    def waypoint_reward(self, s):
        return 0.02 * (1 + self.score(s))

    def search_context(self, s):
        return -np.asarray(s) / self.scales

    def training_identity(self):
        return dict(task="Hover180", version=1, engine=mj.__version__, limit=self.limit)
