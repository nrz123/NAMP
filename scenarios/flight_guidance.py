"""Finite arrival-time control proposals for the 12-D Flight203 body.

The constant-acceleration estimate proposes inputs only. It never predicts
a transition, a value, or a terminal event for the planner.
"""

from math import atan2, hypot

from namp.graph import action_key


class FlightGuidance:
    def __init__(self, env):
        self.goal = tuple(env.goal)
        self.dt = env.substeps * env.model.opt.timestep
        self.radius = env.radius

    def error(self, state):
        return tuple(self.goal[i] - state[i] for i in range(3))

    def margin(self, state):
        return 1 - hypot(*self.error(state)) / self.radius

    def acceleration(self, state, steps):
        t = self.dt * steps
        dx, dy, dz = self.error(state)
        roll, pitch = state[3:5]
        vx, vy, vz = state[6:9]
        # The current tilt still generates thrust while the attitude
        # servo slews. Approximate it by one control interval of delay.
        lag = min(t, self.dt)
        scale = 2 / max(t - lag, self.dt) ** 2
        impulse = 9.81 * lag * (t - lag / 2)
        return (
            (dx - t * vx - impulse * pitch) * scale,
            (dy - t * vy + impulse * roll) * scale,
            2 * (dz - t * vz) / (t * (t + self.dt / 6)),
        )

    def horizons(self, state, left):
        # Choose several possible arrival times, not a prescribed trajectory.
        options = range(min(3, left), left + 1)
        nominal = left
        for h in options:
            ax, ay, az = self.acceleration(state, h)
            if hypot(ax, ay) <= 3.3 and abs(az) <= 2.5:
                nominal = h
                break
        return tuple(dict.fromkeys(max(1, min(left, nominal + k)) for k in (0, 1, -1, 2, -2)))

    def control(self, state, steps, side=0, *, tilt_limit=0.41):
        ax, ay, az = self.acceleration(state, steps)
        if side:
            # Symmetric departures from the current bearing use no obstacle information.
            dx, dy, _ = self.error(state)
            gain = side * 3.6 / max(1e-9, hypot(dx, dy))
            ax, ay = ax - gain * dy, ay + gain * dx
        thrust = max(5.81, min(13.81, 9.81 + az))
        lateral = hypot(ax, ay)
        gain = min(tilt_limit, atan2(lateral, thrust)) / max(1e-12, lateral)
        roll, pitch = -ay * gain, ax * gain
        # Compensate lift using the tilt reachable during THIS control,
        # not the eventual commanded tilt.
        r, p = state[3:5]
        dr, dp = state[9:11]
        tilt2 = (0.9 * r + 0.1 * roll + 0.05 * dr) ** 2 + (
            0.9 * p + 0.1 * pitch + 0.05 * dp
        ) ** 2
        lift = thrust / max(0.7, 1 - 0.5 * tilt2)
        return action_key((max(-1, min(1, (lift - 9.81) / 4)), 2 * roll, 2 * pitch, 0.0))


class RouteGuidance(FlightGuidance):
    """Side of a turn in grid coordinates and safety margins in relative units."""

    def __init__(self, env):
        super().__init__(env)
        self.radius_limit = env.boundary_radius
        self.posts = getattr(env, "posts", (tuple(env.post),) if hasattr(env, "post") else ())
        self.post_radius = getattr(env, "post_radius", None)

    def lateral_axis(self, state):
        dx, dy, _ = self.error(state)
        normal = (-dy, dx)
        axis = int(abs(dx) >= abs(dy))
        return axis, 1 if normal[axis] >= 0 else -1

    def radial_margin(self, x, y):
        return 1 - hypot(x, y) / self.radius_limit

    def clearance(self, state):
        x, y, z, r, p, yaw = state[:6]
        gap = min(
            self.radial_margin(x, y),
            1 - abs(z),
            1 - hypot(r, p) / 0.75,
            1 - abs(yaw),
        )
        for cx, cy in self.posts:
            gap = min(gap, hypot(x - cx, y - cy) / self.post_radius - 1)
        return gap

    @staticmethod
    def residual(expected, state):
        # Scaled tracking errors. Include position, attitude and both velocity blocks.
        return max(
            hypot(*(state[i : i + 3] - expected[i : i + 3])) / scale
            for i, scale in ((0, 0.45), (3, 0.75), (6, 2.0), (9, 3.0))
        )


class LocalClearance(RouteGuidance):
    """Use one metre, as for altitude, to scale distance from the outer wall."""

    def radial_margin(self, x, y):
        return self.radius_limit - hypot(x, y)
