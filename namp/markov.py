"""Decision-local conditional kernels for a free body with shared rotation paths."""

from typing import NamedTuple

import numpy as np

from .state_nodes import ConditionalStateGraph


class Blocks(NamedTuple):
    """One supported triple. A control generates all three components together."""

    x: tuple
    v: tuple
    r: tuple

    @classmethod
    def split(cls, point):
        return cls(point[:3], point[6:9], point[3:6] + point[9:])

    def point(self):
        return self.x + self.r[:3] + self.v + self.r[3:]


class MotionKernel:
    """Sparse deterministic factors, with one row per distinct parent assignment.

    A scene query can supply two rows at once. Rotation depends only on
    (R, angular command). An accompanying velocity path is valid only for
    its own V and full control. Other controls and velocities use the
    shared rotation path to derive their substep velocity increments.
    """

    def __init__(self, scene):
        self.scene = scene
        self.rotations = {}
        self.drivers = {}
        self.velocities = {}

    def successors(self, state, actions, stats):
        """Return in control order, including duplicates, without a marginal product."""
        if not actions:
            return []
        r = state.r
        # One physical query for each missing angular command. Use the
        # first requested thrust and velocity to seed a second, narrower row.
        missing = {}
        for a in actions:
            if (r, a[1:]) not in self.rotations:
                missing.setdefault(a[1:], a)
        if missing:
            seeds = list(missing.values())
            outcomes = self.scene.evaluate(r, state.v, seeds, stats)
            for a, (rotation, path) in zip(seeds, outcomes, strict=True):
                self.rotations[r, a[1:]] = rotation
                self.velocities[state.v, r, a] = path
        stats["rotation_rows"] += len(missing)
        stats["rotation_hits"] += len(actions) - len(missing)

        # Different V or thrust: compute the exact conditional law in this scene.
        new = list(dict.fromkeys(a for a in actions if (state.v, r, a) not in self.velocities))
        if new:
            fresh = [a for a in new if (r, a) not in self.drivers]
            if fresh:
                paths = [self.rotations[r, a[1:]][1] for a in fresh]
                thrust = np.asarray([a[0] for a in fresh])
                impulses = self.scene.impulses(np.asarray(paths), thrust)
                for a, dv in zip(fresh, impulses, strict=True):
                    self.drivers[r, a] = dv
                stats["driver_rows"] += len(fresh)
            dv = np.asarray([self.drivers[r, a] for a in new])
            dv[:, 0] += state.v
            trajectory = np.add.accumulate(dv, axis=1)
            for a, v, dx in zip(
                new, trajectory[:, -1], self.scene.dt * trajectory, strict=True
            ):
                self.velocities[state.v, r, a] = tuple(v.tolist()), dx
        stats["velocity_rows"] += len(missing) + len(new)
        stats["velocity_path_hits"] += len(actions) - len(missing) - len(new)

        paths = [self.velocities[state.v, r, a] for a in actions]
        dx = np.asarray([path[1] for path in paths])
        dx[:, 0] += state.x
        x = np.add.accumulate(dx, axis=1)[:, -1]
        stats["position_rows"] += len(actions)
        return [
            Blocks(tuple(pos), velocity, self.rotations[r, a[1:]][0])
            for pos, (velocity, _), a in zip(x.tolist(), paths, actions, strict=True)
        ]


class MarkovGraph(ConditionalStateGraph):
    """Carry the kernel's linked blocks through Softmax and conditional transport."""

    def __init__(self, *args):
        self.target_groups = {}
        super().__init__(*args)

    def _validate_label(self, label, name):
        if label[0] == "event":
            return super()._validate_label(label, name)
        if label[0] != "groups" or not isinstance(label[1], Blocks):
            raise ValueError("expected a grouped successor")
        if tuple(map(len, label[1])) != (3, 3, 6):
            raise ValueError("invalid kinematic blocks")

    def destination(self, i, label):
        # Materialize physical coordinates only for the exact-node interface.
        blocks = label[1]
        point = self.targets.get(blocks)
        if point is None:
            point = self.targets[blocks] = blocks.point()
            self.target_groups[point] = blocks
        return point
