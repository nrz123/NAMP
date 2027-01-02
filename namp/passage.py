"""Directed face samples using metered, piecewise-linear physical trajectories."""

import numpy as np

from .focused import FocusedUpdates
from .graph import FAIL, GOAL
from .interface import LIVE
from .oracle_reuse import ReusingInterfaces
from .recursive import _center_handle


class PathCache:
    """Share only stationary dynamics, never a passage, window or event label."""

    def __init__(self, sim, axes):
        self.axes = sim.validate_translation(axes)
        self.fixed = [i for i in range(len(sim.env.s)) if i not in self.axes]
        self.env = sim.env
        self.bank = {}

    def fetch(self, states, actions, stats):
        x = np.asarray(states, float)
        controls = tuple(actions)
        n = len(controls)
        keys = [(s.tobytes(), controls) for s in x[:, self.fixed]]
        missing = {k: i for i, k in enumerate(keys) if k not in self.bank}
        if missing:
            batch = np.repeat(x[list(missing.values())], n, axis=0)
            paths, steps = self.env.predict_paths(
                batch, np.tile(controls, (len(missing), 1)), self.axes
            )
            stats["batch_launches"] += 1
            for field in ("oracle_samples", "face_calls", "batch_queries"):
                stats[field] += len(batch)
            if (
                paths.ndim != 3
                or not paths.shape[1]
                or paths.shape[::2] != batch.shape
                or steps.shape != (paths.shape[1], len(batch), len(self.axes))
                or not np.isfinite(paths).all()
                or not np.isfinite(steps).all()
            ):
                raise ValueError("invalid physical trajectory")
            for j, k in enumerate(missing):
                block = slice(n * j, n * (j + 1))
                self.bank[k] = paths[block], steps[:, block]
        stats["path_requests"] += len(x) * n
        stats["path_hits"] += (len(x) - len(missing)) * n
        stats["translated_predictions"] += (len(x) - len(missing)) * n
        paths = np.stack([self.bank[k][0] for k in keys])
        if self.axes:
            # Accumulate from each source in the simulator's substep order.
            pos = np.repeat(x[:, None, self.axes], n, axis=1)
            for t, change in enumerate(
                np.stack([self.bank[k][1] for k in keys], axis=0).swapaxes(0, 1)
            ):
                pos += change
                paths[:, :, t, self.axes] = pos
        return paths


def intersects(start, end, lower, upper, disks=()):
    """Positive-duration overlap of a segment and a half-open joint box.

    Only segments starting inside the physical domain are supplied. On an
    outward leg through a disk the entry into the box must precede disk exit.
    """
    delta = end - start
    flat = delta == 0
    outside = np.any(flat & ((start < lower) | (start >= upper)), axis=-1)
    scale = np.where(flat, 1.0, delta)
    a, b = (lower - start) / scale, (upper - start) / scale
    enter = np.max(np.where(flat, 0.0, np.minimum(a, b)), axis=-1, initial=0.0)
    leave = np.min(np.where(flat, 1.0, np.maximum(a, b)), axis=-1, initial=1.0)
    hit = ~outside & (leave > enter)
    for i, j, radius in disks:
        u = start[..., i] + enter * delta[..., i]
        v = start[..., j] + enter * delta[..., j]
        hit &= u * u + v * v < radius * radius
    return hit


def classify(paths, events, lower, upper, origin, radii, disks=()):
    """One vote per source/target pair. Paths include the source at index zero.

    Inputs have leading axes (pair, control, time). Stop at the first
    physical event or window exit. A later event outside B does not belong
    to a previous passage through B.
    """
    end = paths[:, :, 1:]
    inside = np.all(abs(end - origin) <= radii, axis=-1)
    stop = (events != 0) | ~inside
    active = np.ones_like(stop)
    active[:, :, 1:] = ~np.logical_or.accumulate(stop[:, :, :-1], axis=2)
    landed = np.all((end >= lower[:, None, None]) & (end < upper[:, None, None]), axis=-1)
    at_end = np.zeros_like(stop)
    at_end[:, :, -1] = True
    landing = active & inside & landed & (at_end | stop)
    goal = np.any(landing & (events > 0), axis=(1, 2))
    failure = np.any(landing & (events < 0), axis=2)
    direct = np.any(landing, axis=2)

    # Discard segments with disjoint bounding boxes before the slab test.
    start = paths[:, :, :-1]
    lo = np.maximum(lower, origin - radii)
    hi = np.minimum(upper, origin + radii)
    possible = (
        active
        & ~direct[:, :, None]
        & np.all(np.maximum(start, end) >= lo[:, None, None], axis=-1)
        & np.all(np.minimum(start, end) < hi[:, None, None], axis=-1)
    )
    i, j, t = np.nonzero(possible)
    passed = np.zeros(len(paths), bool)
    if len(i):
        hit = intersects(start[i, j, t], end[i, j, t], lo[i], hi[i], disks)
        passed[i[hit]] = True
    live = passed | np.any(direct & ~failure, axis=1)
    labels = [
        GOAL if g else LIVE if v else FAIL if f else None
        for g, v, f in zip(goal, live, failure.any(axis=1), strict=True)
    ]
    return labels, passed & ~direct.any(axis=1)


class PassageUpdates(ReusingInterfaces):
    """Sample initial cells on A's side only, independently of lower-chain reach."""

    def __init__(self):
        super().__init__()
        self.extrema = {}

    def prepare_paths(self, planner, cells):
        sim = planner.boundary
        sources = {}
        for cell in cells:
            if cell in self.probes:
                continue
            self.probes[cell] = None
            box = sim.grid.box(cell, (1,) * planner.d)
            if not box.volume or not planner.window.contains(box.mid):
                continue
            handle = _center_handle(sim, cell)
            state = sim.state(handle)
            if not sim.event(handle) and planner.regions._anchor(sim.env.feat(state)) is None:
                sources[cell] = state
        if not sources:
            return
        planner.metrics["interface_sources"] += len(sources)
        states = np.array(list(sources.values()))
        paths = planner.paths.fetch(states, self.face_controls(planner), planner.metrics)
        events = sim.env.path_events(paths)
        starts = np.broadcast_to(states[:, None, None], paths[:, :, :1].shape)
        paths = np.concatenate([starts, paths], axis=2)
        # A face that no control can reach on its normal axis cannot be
        # crossed. This cheap bound never decides a positive vote.
        lower, upper = paths.min(axis=(1, 2)), paths.max(axis=(1, 2))
        for i, cell in enumerate(sources):
            self.probes[cell] = paths[i], events[i]
            self.extrema[cell] = lower[i], upper[i]

    def ballots(self, planner, exp, faces):
        if hasattr(self, "edge_votes"):
            yield from self.edge_votes(planner, exp, faces)
            return
        # If fewer than m cells exist, use each exactly once. A sample may
        # belong to several faces, but its trajectory is obtained only once.
        faces = [(a, s, b, tuple(dict.fromkeys(draws))) for a, s, b, draws in faces]
        self.prepare_paths(planner, dict.fromkeys(c for *_, draws in faces for c in draws))
        view = planner.regions.view(exp)
        window = planner.window
        pairs, boxes = [], []
        for axis, sign, dest, draws in faces:
            box = window.grid.box(view.center(dest), view.width)
            for cell in draws:
                if self.probes[cell] is None:
                    continue
                low, high = self.extrema[cell]
                if (sign > 0 and high[axis] < box.lo[axis]) or (
                    sign < 0 and low[axis] >= box.hi[axis]
                ):
                    continue
                pairs.append((cell, dest))
                boxes.append(box)
        votes = {}
        if pairs:
            paths, events = zip(*(self.probes[c] for c, _ in pairs), strict=True)
            labels, only = classify(
                np.stack(paths),
                np.stack(events),
                np.array([b.lo for b in boxes]),
                np.array([b.hi for b in boxes]),
                np.asarray(window.origin),
                np.asarray(window.rules.radii),
                window.grid.domain.disks,
            )
            planner.metrics["passage_only_votes"] += int(only.sum())
            votes = dict(zip(pairs, labels, strict=True))
        for axis, sign, dest, draws in faces:
            yield axis, sign, dest, [votes.get((cell, dest)) for cell in draws]


class FocusedPassage(FocusedUpdates, PassageUpdates):
    """Apply the existing dimension priority and fallback before balloting."""
