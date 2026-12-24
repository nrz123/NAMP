"""Matrix backend for the regional planner. Preserve the incremental graph lifecycle."""

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from . import propagation
from .abstraction import Projection
from .coordinates import exponent
from .graph import DEAD, ChildEdge, event_of
from .incremental import DynamicModel, Updates


def _integer_array(points):
    # Object arithmetic preserves exact half-up projection outside int64.
    try:
        a = np.asarray(points, dtype=np.int64)
    except OverflowError:
        return np.asarray(points, dtype=object)
    if a.size and (a.max() >= 2**60 or a.min() < -(2**60)):
        return a.astype(object)
    return a


class MatrixProjection(Projection):
    """Project both endpoints in one array and coalesce each law by column ID."""

    def __init__(self, lower, scale, cache, grid=None):
        self.lower, self.scale = lower, scale
        self.known = set(lower.points)
        self.buckets = defaultdict(list)
        widths = _integer_array(
            [1 << (b - a) for a, b in zip(exponent(lower.exp), exponent(scale), strict=True)]
        )
        points = _integer_array(lower.points)
        mapped = (points + widths // 2) // widths
        if grid is not None:
            grid.project(points, mapped, lower.exp, scale)
        self.mapped = list(map(tuple, mapped.tolist()))
        missing = {}
        self.edges = {}
        for i, row in enumerate(lower.rows):
            self.buckets[self.mapped[i]].append(i)
            for lab, _ in row.prob.keys() | row.validation.keys():
                if lab[0] != "delta":
                    continue
                key = lower.points[i], lab
                if key in cache:
                    self.edges[i, lab] = cache[key]
                else:
                    missing[i, lab] = lab[1]
        if missing:
            src = [i for i, lab in missing]
            dst = points[src] + _integer_array(list(missing.values()))
            ends = (dst + widths // 2) // widths
            if grid is not None:
                grid.project(dst, ends, lower.exp, scale)
            delta = ends - mapped[src]
            for (i, lab), x, y, d in zip(
                missing, dst.tolist(), ends.tolist(), delta.tolist(), strict=True
            ):
                value = (("delta", tuple(d), *lab[2:]), tuple(x), tuple(y))
                self.edges[i, lab] = cache[lower.points[i], lab] = value

    def label(self, index, label):
        return self.edges[index, label][0] if label[0] == "delta" else label

    def law(self, index, distribution):
        keys = []
        for lab, t in distribution:
            mapped = self.label(index, lab)
            if mapped[0] == "delta" and len(mapped) == 2 and not any(mapped[1]):
                mapped = DEAD
            keys.append((mapped, t))
        return propagation.aggregate(keys, list(distribution.values()))

    def route(self, index, law):
        row = self.lower.rows[index]
        out = defaultdict(Counter)
        for (lab, t), p in row.prob.items():
            if event_of(lab) is not None:
                continue
            mapped, x, y = self.edges[index, lab]
            if x not in self.known and y not in self.buckets and (mapped, t) in law:
                out[mapped, t][ChildEdge(index, row.row_id, lab, t)] = p
        return dict(out)


class MatrixModel(DynamicModel):
    """One graph per scale. Changes invalidate numeric views, never the region field."""

    advance_matrix = propagation.advance

    def _index_rows(self):
        self._checked = set()
        super()._index_rows()
        self._reset()
        self.refresh = [(i, j) for i, rows in enumerate(self.rows) for j in range(len(rows))]
        self.bonus = np.zeros_like(self.b)

    def _reset(self):
        self._selection = None
        self._external = None
        self._transitions = {}

        self._single = {}

    def _validate_label(self, label, name):
        # The same immutable label appears in training, validation, the
        # witness table and the discounted operator. Check just once per graph.
        if label not in self._checked:
            super()._validate_label(label, name)
            self._checked.add(label)

    def patch(self, planner, groups, rows, points):
        if points == self.points and all(
            len(a) == len(b) and all(x is y for x, y in zip(a, b))
            for a, b in zip(rows, self.rows, strict=True)
        ):
            self.groups = groups
            self.root_choice = None
            self.refresh = ()
            planner.metrics["unchanged_graphs"] += 1
            return
        super().patch(planner, groups, rows, points)
        self._reset()

    def transitions(self, i, j):
        key = i, j
        if key not in self._transitions:
            row = self.forward_row(i, j)
            entries = []
            for edge, p in row.prob.items():
                target, token = propagation.transition(self, i, edge)
                front = row.front.get(edge) if target[0] in ("known", "unknown") else None
                entries.append((target, p, front, token))
            self._transitions[key] = entries
        return self._transitions[key]

    def refresh_bonus(self, beta, visits):
        # Apply the same sparse transition operator to destination novelty.
        cols, prob, count = [], [], []
        if not self.refresh:
            return
        self._selection = None
        for i, j in self.refresh:
            self.bonus[i, j] = 0
            for (lab, _), p in self.rows[i][j].prob.items():
                if event_of(lab) is not None or (lab[0] == "delta" and not any(lab[1])):
                    continue
                k = self.destination(i, lab)
                dst = self.point_ix.get(k)
                if dst is not None and self.dead(dst) or self.regions.anchor(k) is not None:
                    continue
                cols.append(i * self.maxa + j)
                prob.append(p)
                count.append(visits[k])
        if cols:
            weights = beta * np.asarray(prob) / np.sqrt(1.0 + np.asarray(count))
            self.bonus += propagation.reduce_columns(cols, weights, self.b.size).reshape(
                self.b.shape
            )

    def _pack(self, i):
        # Off-graph points may still have a value. Include them once in a
        # compact vector, with a sparse action x destination operator.
        points = {}
        rows, col, coeff = [], [], []
        indices = range(self.n) if i is None else (i,)
        for k in indices:
            offset = k * self.maxa if i is None else 0
            for j, target, weight in self._outside[k]:
                rows.append(offset + j)
                col.append(points.setdefault(target, len(points)))
                coeff.append(weight)
        return tuple(points), rows, col, np.asarray(coeff)

    def _outside_values(self, points):
        get = self.store.get
        return np.asarray([get(k, 0.0) for k in points])

    def scores(self, i=None, values=None):
        if values is None:
            values = self.values()
        if i is None:
            q = self.D @ values + self.b
            if self._external is None:
                self._external = self._pack(None)
            batch = self._external
        else:
            q = self.D[i] @ values + self.b[i]
            if i not in self._single:
                self._single[i] = self._pack(i)
            batch = self._single[i]
        points, rows, col, coeff = batch
        if rows:
            v = self._outside_values(points)
            # Scatter into q in edge order, including multiple edges per action.
            np.add.at(q.reshape(-1), rows, coeff * v[col])
        return q

    def plan_select(self):
        key = self.regions.field.revision, self.root_choice
        if self._selection is None or self._selection[0] != key:
            chosen = super().plan_select()
            chosen.flags.writeable = False
            self._selection = key, chosen
        return self._selection[1]


class MatrixUpdates(Updates):
    model_type = MatrixModel

    def __init__(self):
        super().__init__()
        self.blocks = {}

    def begin(self):
        super().begin()
        self.root_fit = None

    def projection(self, lower, scale):
        return MatrixProjection(
            lower,
            scale,
            self.labels[tuple(lower.exp), tuple(scale)],
            getattr(self, "grid", None),
        )


def label_batch(sim, source, handles):
    """Integer increments for both training and holdout, including terminal samples."""
    from .graph import FAIL, GOAL

    sim.prepare_points(handles)
    points = _integer_array([sim.point(k) for k in handles])
    deltas = (points - _integer_array(source)).tolist()
    labels = []
    for k, delta in zip(handles, deltas, strict=True):
        event = sim.event(k)
        lab = ("delta", tuple(delta))
        if event:
            lab += (GOAL if event == 1 else FAIL,)
        labels.append((lab, 1))
    return labels


def representative_rows(planner, handle, cached_row):
    """One block per point per plan. Fitted proposals never mutate this block."""
    from .sampling import raw_row

    blocks = planner.increment.blocks
    key = planner.boundary.point(handle)
    if key not in blocks:
        if hasattr(planner.increment, "prepare_rows"):
            samples = planner.increment.prepare_rows(planner, handle)
        else:
            samples = [raw_row(planner, handle, a) for a in planner.actions]
        planner.boundary.prepare_points(
            k for splits in samples for split in splits for k in split
        )
        blocks[key] = [cached_row(planner, handle, a) for a in planner.actions]
    return blocks[key].copy()


def projected_control(choices, values):
    """Approximate the bounded ridge quadratic maximum with 6 projected steps."""
    from .graph import action_key

    actions = tuple(r.action for r in choices)
    ridge, upper = _fit_basis(actions)
    coefficients = ridge @ values
    x = np.asarray(actions[int(values.argmax())], dtype=float)
    d = len(x)
    h = np.zeros((d, d))
    h[upper] = coefficients[d + 1 :]
    h += h.T.copy()
    b = coefficients[1 : d + 1]
    step = 1.0 / max(float(np.max(np.abs(h).sum(axis=1))), 1e-10)
    for _ in range(6):
        y = np.clip(x + step * (b + h @ x), -1.0, 1.0)
        if np.array_equal(x, y):
            break
        x = y
    return action_key(x)


@lru_cache(maxsize=32)
def _fit_basis(actions):
    from .fine import basis

    features = np.stack([basis(a) for a in actions])
    gram = features.T @ features + 1e-3 * np.eye(features.shape[1])
    return np.linalg.solve(gram, features.T), np.triu_indices(len(actions[0]))
