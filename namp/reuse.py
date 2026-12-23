"""R186. Reuse structure within a planning call. Values still come from regions."""

from copy import copy

import numpy as np

from . import sampling
from .attention import SparseChain, adaptive_input
from .matrix import MatrixModel, MatrixUpdates

MIN_BATCH = 24


class CachedModel(MatrixModel):
    _buffers = None

    def patch_buffers(self, planner, n, width, keep, a):
        """Grow geometrically. Re-exposed tails must never reveal an old edge."""
        prev = self._buffers
        if prev is None or prev[0].shape[0] < n or prev[0].shape[1] < width:
            cap = max(n, 12 if prev is None else prev[0].shape[0] * 2)
            w = max(self.maxa + 1, width)
            D = np.zeros((cap, w, cap))
            b = np.full((cap, w), -np.inf)
            bonus = np.zeros_like(b)
            D[:keep, :a, :keep] = self.D[:keep, :a, :keep]
            b[:keep, :a] = self.b[:keep, :a]
            bonus[:keep, :a] = self.bonus[:keep, :a]
            self._buffers = D, b, bonus
            planner.metrics["buffer_grows"] += 1
        else:
            D, b, bonus = prev
            D[keep:n, :width, :n] = 0
            D[:keep, :width, keep:n] = 0
            D[:keep, a:width, :keep] = 0
            b[keep:n, :width] = b[:keep, a:width] = -np.inf
            bonus[keep:n, :width] = bonus[:keep, a:width] = 0
            planner.metrics["buffer_reuses"] += 1
        return D[:n, :width, :n], b[:n, :width], bonus[:n, :width]

    def _index_rows(self):
        super()._index_rows()
        self._best = {}
        self._revision = None

    def patch(self, planner, groups, rows, points):
        single, transitions = self._single, self._transitions
        old, outside = self.rows, self._outside
        super().patch(planner, groups, rows, points)
        if single is self._single:
            return
        # The incremental index marks relinks as well as replaced actions.
        changed = {i for i, j in self.refresh}
        changed.update(k if isinstance(k, int) else k[0] for k in self.dirty)
        for i in list(self._best):
            if i >= self.n or i in changed or len(old[i]) != len(rows[i]):
                del self._best[i]
        for i, packed in single.items():
            if i < self.n and i not in self.dirty and outside[i] == self._outside[i]:
                self._single[i] = packed
        for key, edges in transitions.items():
            i, j = key
            if i < self.n and i not in changed and j < len(rows[i]):
                self._transitions[key] = edges
        planner.metrics["outside_reuses"] += len(self._single)
        planner.metrics["edge_reuses"] += len(self._transitions)

    def plan_select(self):
        # Hints can change independently of the field. Fall back to the full operator.
        if self.hints:
            self._selection = None
            chosen = super().plan_select()
            self._selection = None
            return chosen
        stamp = self.regions.field.revision
        if self._revision != stamp:
            self._best.clear()
            self._revision = stamp
        key = stamp, self.root_choice
        if self._selection is None or self._selection[0] != key:
            missing = [i for i in range(self.n) if i not in self._best]
            if missing:
                v = self.values()
                q = self.D[missing] @ v + self.b[missing]
                for pos, i in enumerate(missing):
                    if not self._outside[i]:
                        continue
                    if i not in self._single:
                        self._single[i] = self._pack(i)
                    pts, rows, col, coeff = self._single[i]
                    x = self._outside_values(pts)
                    np.add.at(q[pos], rows, coeff * x[col])
                if self.filter_self_loops:
                    for pos, index in enumerate(missing):
                        self.mask_stopped(index, q[pos])
                self._best.update(zip(missing, np.argmax(q + self.bonus[missing], axis=1)))
            self.stats["selection_reuses"] += self.n - len(missing)
            chosen = np.fromiter(
                map(self._best.__getitem__, range(self.n)), dtype=int, count=self.n
            )
            if self.root_choice is not None:
                chosen[self.root] = self.root_choice
            chosen.flags.writeable = False
            self._selection = key, chosen
        return self._selection[1]


class CachedUpdates(MatrixUpdates):
    model_type = CachedModel

    def __init__(self):
        super().__init__()
        self.slots = {}
        self._inputs = {}
        self.prepared = {}

    def model(self, planner, *args, **kwargs):
        graph = super().model(planner, *args, **kwargs)
        graph.stats = planner.metrics
        return graph

    def inputs(self, planner, graph, chain):
        """Identity includes out-of-window arrivals and unbinned task coordinates."""
        env = planner.boundary.env
        task = env.search_context(env.s)
        cfg = planner.c
        signature = (
            cfg.c_window,
            cfg.max_exp,
            tuple(graph.exp),
            graph.points[chain["root"]],
            tuple((graph.points[i], float(p)) for i, p in chain["arrivals"].items() if p > 0),
            None if task is None else np.asarray(task, float).tobytes(),
        )
        if signature in self._inputs:
            planner.metrics["c_input_hits"] += 1
            return self._inputs[signature]
        local = SparseChain.from_chain(graph, chain, cfg.c_window)
        features, matrix, bins = adaptive_input(graph, chain, cfg, task, local=local)
        # Keep the original key for legacy PUCT. Both snapshots share the frozen CSR.
        key = copy(local)
        object.__setattr__(key, "context", bins)
        planner.metrics["c_input_builds"] += 1
        planner.metrics["c_local_shared"] += int(local is features)
        self._inputs[signature] = local, features, matrix, key
        return self._inputs[signature]

    def prepare_rows(self, planner, handle):
        cell = sampling.cell_key(planner, handle)
        sim = planner.boundary
        if (
            planner.engine in ("batch", "mapped")
            and sim.b is None
            and callable(getattr(sim.env, "predict_many", None))
        ):
            missing = [
                a for a in dict.fromkeys(planner.actions) if (cell, a) not in planner.raw
            ]
            if missing:
                splits = [s[: planner.c.samples] for s in sampling.bank(planner, handle)]
                live = [h for group in splits for h in group if not sim.event(h)]
                n = len(missing) * len(live)
                if n >= MIN_BATCH:
                    targets = iter(sim.transition_batch(live, missing))
                    planner.metrics["oracle_samples"] += n
                    planner.metrics["batch_queries"] += n
                    planner.metrics["batch_launches"] += 1
                    for a in missing:
                        planner.raw[cell, a] = [
                            [h if sim.event(h) else next(targets) for h in group]
                            for group in splits
                        ]
        samples = []
        for a in planner.actions:
            row = planner.raw.get((cell, a))
            if row is None:
                row = sampling.raw_row(planner, handle, a)
            self.prepared[cell[0], a] = row
            samples.append(row)
        return samples
