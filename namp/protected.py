"""Re-use certified local transitions and retain a physically measured competitor."""

from math import hypot

import numpy as np

from .candidate import schedule
from .demand import Block, DemandReview
from .passage import PathCache
from .timed_review import exposure


class ActionPaths(PathCache):
    """Reuse individual controls even when the prefix and complement change."""

    def fetch(self, states, actions, stats):
        x = np.asarray(states, float)
        actions = tuple(actions)
        n = len(actions)
        keys = [(s.tobytes(), a) for s in x[:, self.fixed] for a in actions]
        missing = {k: i for i, k in enumerate(keys) if k not in self.bank}
        if missing:
            batch = x[np.array(list(missing.values())) // n]
            paths, steps = self.env.predict_paths(batch, [k[1] for k in missing], self.axes)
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
            for j, key in enumerate(missing):
                self.bank[key] = paths[j], steps[:, j]
        stats["translated_predictions"] += len(keys) - len(missing)
        stats["path_requests"] += len(keys)
        stats["path_hits"] += len(keys) - len(missing)
        paths = np.stack([self.bank[k][0] for k in keys])
        if self.axes:
            pos = np.repeat(x[:, self.axes], n, axis=0)
            for t, change in enumerate(np.stack([self.bank[k][1] for k in keys], axis=1)):
                pos += change
                paths[:, t, self.axes] = pos
        return paths.reshape(len(x), n, *paths.shape[1:])


def equivalent_box(low, high, box, axes, disks):
    """Erase only constraints strictly inactive over every segment.

    A translated coordinate remains in the key when it can affect the slab
    test or a disk exit. A half-open face touched at equality is retained.
    """
    inactive = [a < x and y < b for a, b, x, y in zip(box.lo, box.hi, low, high, strict=True)]
    keep = set()
    for i, j, radius in disks:
        if (i in axes or j in axes) and hypot(
            max(abs(low[i]), abs(high[i])), max(abs(low[j]), abs(high[j]))
        ) >= radius - 1e-10:
            keep.update((i, j))
    active = tuple((k, box.lo[k], box.hi[k]) for k, off in enumerate(inactive) if not off)
    return active, tuple(k for k in axes if not inactive[k] or k in keep)


class RelativeBlock(Block):
    """No label transfer across different event masks or clipped windows."""

    def __init__(self, p, actions):
        super().__init__(p, actions)
        self.signatures = {}

    def evidence_key(self, p, c, exp, dest, box):
        if not self.inside(p, c):
            return c, exp, dest
        if c not in self.signatures:
            paths, events = self.probes[c]
            x = paths[0, 0]
            self.signatures[c] = (x[p.paths.fixed].tobytes(), events.tobytes()), tuple(x)
        fixed, x = self.signatures[c]
        low, high = self.extrema[c]
        bounds, keys = equivalent_box(low, high, box, p.paths.axes, p.window.grid.domain.disks)
        return ("local", fixed, bounds, tuple((i, x[i]) for i in keys))


def allocation(p, graph, passes, attempts):
    candidate = schedule(p, graph, passes, attempts)
    if candidate is None or len(passes) <= p.c.value_iterations:
        return candidate
    now, old = passes[-1], passes[-2]
    # Give a competitive target at least one pinned pass. Never terminate
    # the configured base iterations or infer a hit from a coarse cell.
    change = max(
        abs(a - b) for a, b in zip(now["before_vector"], now["after_vector"], strict=True)
    )
    reach = p.increment.reach
    gain = reach[len(passes) - 1] - max(reach[: len(passes) - 1])
    stable = now.get("preview") is not None and now.get("preview") == old.get("preview")
    if change <= 0.025 and gain <= 0.05 and (stable or attempts[candidate]):
        p.audit["saturation"] = [
            len(passes),
            float(change),
            float(gain),
            stable,
            attempts[candidate],
        ]
        now.pop("request", None)
        return None
    return candidate


def physical_score(t, guidance, decay, left):
    margin = guidance.margin(t.state)
    return (
        decay ** len(t.path) * (0.8 + 0.2 * margin)
        + 0.30 * t.clearance
        - exposure(t.clearance, margin, left - len(t.path), left)
    )


def protection(scores, sources, current):
    """Prefer a measured fine chain or revalidated suffix in a narrow physical tie."""
    eligible = [i for i, k in enumerate(sources) if k not in ("ranked", "coarse")]
    if not eligible:
        return current
    best = max(eligible, key=scores.__getitem__)
    exact = [i for i in eligible if sources[i] in ("chain", "suffix")]
    if exact:
        k = max(exact, key=scores.__getitem__)
        if scores[k] >= scores[best] - 0.03:
            best = k
    return best


class ProtectedReview(DemandReview):
    block_type = RelativeBlock

    def __init__(self):
        super().__init__()
        self.reach = []

    def begin(self):
        super().begin()
        self.reach.append(0.0)

    def partition_model(self, p, lower, exp):
        g = super().partition_model(p, lower, exp)
        root = g.points[g.root]
        # Largest admitted displacement in initial-cell units, including
        # velocity and attitude. Distinct from the 5% spatial audit metric.
        distance = max(
            sum(abs(a - b) * (1 << e) for a, b, e in zip(pt, root, exp, strict=True))
            for pt in g.points
        )
        self.reach[-1] = max(self.reach[-1], distance)
        return g

    def alternatives(self, p, hits, q, report):
        self.commit_first = False
        original = super().alternatives(p, hits, q, report)
        roomy = [t for t in hits if t.clearance >= p.thresholds.gap]
        pool = roomy or hits
        if len(pool) < 2:
            return original
        first = original[0][0]
        left = p.boundary.env.limit - p.boundary.env.steps
        scores = [float(physical_score(t, p.guidance, p.layer_decay, left)) for t in pool]
        sources = [
            "coarse" if id(t) in self.new or id(t) in self.reserved else t.source for t in pool
        ]
        current = next(i for i, t in enumerate(pool) if t is first)
        j = protection(scores, sources, current)
        conflict = pool[j].path[0] != first.path[0]
        # The measured suffix or exact chain gets a small tie allowance.
        # An alternative feedback maneuver must instead improve nominal safety.
        offset = -0.03 if sources[j] in ("chain", "suffix") else 0.03
        lead = conflict and scores[j] >= scores[current] + offset
        # No untested switch in case the stress batch is unaffordable.
        if conflict and p.remaining_calls(p.boundary.env) < 12 * (left - 1):
            return original
        self.check_near = conflict
        indices = []
        order = sorted(range(len(pool)), key=scores.__getitem__, reverse=True)
        for k in [
            j if lead else current,
            current if lead else j,
            *(self.pool[id(t)] for t, _ in original),
            *order,
        ]:
            if all(pool[k].path[0] != pool[i].path[0] for i in indices):
                indices.append(k)
                if len(indices) == 3:
                    break
        if len(indices) == 1:
            return original
        known = {id(t): (t, f) for t, f in original}
        result = []
        for i in indices:
            t = pool[i]
            option = known.get(id(t))
            if option is None:
                option = super().alternatives(p, [t], q, report)[0]
            result.append(option)
        self.commit_first = lead
        p.audit["guard"] = dict(
            current=current,
            protected=j,
            scores=scores,
            sources=sources,
            indices=indices,
            original=[self.pool[id(t)] for t, _ in original],
            roots=[t.path[0] for t in pool],
            conflict=conflict,
            lead=lead,
        )
        return result
