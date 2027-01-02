"""Offline R237 geometry checks. No bound or replay data is used for control."""

from math import hypot

import numpy as np


def envelope(env, substep):
    """Outer disk of horizontal positions after j substeps of the next action."""
    if not 1 <= substep <= env.substeps:
        raise ValueError("the wind impulse ends this bound after one decision")
    dt = env.model.opt.timestep
    center = env.s[:2] + dt * substep * env.s[6:8]
    # Flight203 has no contact or horizontal gravity, mass 1 and hub thrust
    # <= 9.81 + 4. Each velocity update precedes the position update.
    radius = 13.81 * dt**2 * substep * (substep + 1) / 2
    return center, radius


def forced_step(env):
    """Sufficient condition for contact on the next step from this replay state."""
    if env.event(env.s):
        raise ValueError("expected a nonterminal start")
    for j in range(1, env.substeps + 1):
        center, radius = envelope(env, j)
        if env.clearance(center) + radius < -1e-8:
            return j
    return 0


def geometry(cls, seed, task, seq, outcome):
    env = cls(seed, task)
    axis = env.goal[:2] / hypot(*env.goal[:2])
    signed = 0.0
    certificate = 0
    for i, row in enumerate(seq):
        if row["cut"]:
            break
        u = tuple(map(float, row["action"].split()))
        if i == 0:
            # Positive if the target thrust direction tilts towards +normal.
            signed = -float(np.dot(axis, u[1:3]))
        if i == len(seq) - 1 and outcome == "post":
            certificate = forced_step(env)
        env.step(u)
    return signed, certificate


def check_pair(left, right, seed, task):
    a, b = left(seed, task), right(seed, task)
    for name in ("s", "goal", "wind"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    axis = a.goal[:2] / np.linalg.norm(a.goal[:2])
    center = np.outer(a.centers @ axis, axis)
    np.testing.assert_array_equal(2 * center - a.centers, b.centers)
    assert a.post_radius == b.post_radius
