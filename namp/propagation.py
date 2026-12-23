"""Matrix propagation on the current frontier. No allocation over the state space."""

from collections import Counter, defaultdict

import numpy as np

from .graph import FAIL, GOAL, REPEAT, ChildEdge


def reduce_columns(columns, data, size):
    """COO scatter-add, equivalent to data @ one_hot(columns, size)."""
    return np.bincount(columns, weights=data, minlength=size)


class Frontier:
    """One sparse source-to-target matrix and a sparse edge-to-witness matrix.

    The dictionaries provide stable *identities*, not a numerical multiply loop.
    In particular, two different unknown targets must not share an event column.
    """

    def __init__(self, g, chain, selected):
        targets = {}
        source, column, prob = [], [], []
        self.backing = []
        self.handles = []
        shares = []
        self.nodes = list(chain.mass)
        for r, i in enumerate(self.nodes):
            j = int(selected[i])
            row = g.forward_row(i, j)
            for target, p, front, anchor in g.transitions(i, j):
                if p > 0 and chain.mass[i] > 0:
                    if anchor is not None:
                        chain.anchors.add(anchor)
                    elif target == GOAL:
                        chain.anchors.update(row.anchors)
                if front:
                    self.backing.extend([len(prob)] * len(front))
                    self.handles.extend(front)
                    shares.extend(front.values())
                source.append(r)
                column.append(targets.setdefault(target, len(targets)))
                prob.append(p)
        self.targets = list(targets)
        self.source = np.asarray(source, dtype=np.intp)
        self.col = np.asarray(column, dtype=np.intp)
        # Sparse p_next = p_current @ P_selected. Never form an n x n x a tensor.
        weights = np.asarray(list(chain.mass.values()), dtype=float)[self.source]
        self.data = weights * prob
        self.mass = reduce_columns(self.col, self.data, len(targets))
        self.backing = np.asarray(self.backing, dtype=np.intp)
        self.requests = weights[self.backing] * shares

    def admissions(self):
        # Admission breaks ties by source ID. The chain itself retains arrival
        # order, even when the previous layer was not sorted by node number.
        ordered = self.nodes == sorted(self.nodes)
        if ordered:
            columns, masses = self.col, self.mass
        else:
            order = np.argsort(self.nodes, kind="stable")
            rank = np.empty_like(order)
            rank[order] = np.arange(len(order))
            perm = np.argsort(rank[self.source], kind="stable")
            columns = self.col[perm]
            masses = reduce_columns(columns, self.data[perm], len(self.targets))
        arrivals = Counter()
        for j in dict.fromkeys(columns.tolist()):
            kind, key = self.targets[j]
            if kind == "unknown":
                arrivals[key] = float(masses[j])
        witnesses = defaultdict(Counter)
        if self.handles:
            idx = (
                np.arange(len(self.handles))
                if ordered
                else np.argsort(rank[self.source[self.backing]], kind="stable")
            )
            dest = self.col[self.backing]
            keys = [(int(dest[i]), self.handles[i]) for i in idx]
            for (j, handle), amount in aggregate(keys, self.requests[idx]).items():
                kind, key = self.targets[j]
                if kind == "unknown":
                    witnesses[key][handle] = amount
        return arrivals, witnesses

    def propagate(self, chain, added):
        # Resolve all destinations before updating arrivals. Parallel arrivals
        # in one layer coalesce; only *earlier* layers can suppress a node.
        ids, stopped, repeated = [], [], []
        for kind, key in self.targets:
            dst = key if kind == "known" else added.get(key) if kind == "unknown" else None
            ids.append(dst)
            stopped.append(dst is None)
            repeated.append(
                dst in chain.arrivals
                if dst is not None
                else kind == "unknown" and key in chain.seen_unknown
            )
        repeat = np.asarray(repeated, dtype=bool)
        stop = np.asarray(stopped, dtype=bool)
        live = ~(stop | repeat)
        if self.handles:
            dest = self.col[self.backing]
            keep = ~repeat[dest]
            keys = [self.handles[i] for i in np.flatnonzero(keep)]
            chain.front.update(aggregate(keys, self.requests[keep]))
            # Legacy evidence can cover only a fraction of a stopped edge.
            # Unclassified positive mass is stopped too, never renormalized.
            parts = reduce_columns(self.backing, self.requests, len(self.data))
            missing = self.data - parts
            correction = np.zeros_like(missing)
            correction[self.backing] = -missing[self.backing]
            correction[(missing > 1e-12) | ~stop[self.col]] = 0
            self.mass += reduce_columns(self.col, correction, len(self.targets))
        following = {ids[j]: float(self.mass[j]) for j in np.flatnonzero(live)}
        if repeat.any():
            chain.events[REPEAT] += float(self.mass[repeat].sum())
        for j in np.flatnonzero(stop & ~repeat):
            label = self.targets[j]
            chain.events[label] += float(self.mass[j])
            if label[0] == "unknown":
                chain.seen_unknown.add(label[1])
        chain.arrivals.update(following)
        chain.mass = following


def aggregate(keys, weights):
    if not keys:
        return {}
    ids = {}
    col = [ids.setdefault(k, len(ids)) for k in keys]
    return dict(zip(ids, reduce_columns(col, weights, len(ids)).tolist(), strict=True))


def advance(g, chain, selected, admit):
    if len(chain.layers) == 1:
        point = g.points[g.root]
        v = g.regions.anchor(point)
        if v is not None:
            chain.events[g.regions._stop(point, v, chain, 1.0)] += 1.0
            chain.mass = {}
            return
    layer = Frontier(g, chain, selected)
    threshold = getattr(getattr(g, "policy", None), "arrival", 0.0)
    if threshold:
        from .filtered import prune_arrivals

        prune_arrivals(layer, chain, threshold)
    added = admit(g, layer) if admit is not None else {}
    layer.propagate(chain, added)


def descend(levels, front):
    """Multiply successive sparse child-edge incidence matrices by request mass."""
    masses = front
    for lower in reversed(levels[:-1]):
        src, handles, weights, denominators = [], [], [], []
        for i, edge in enumerate(masses):
            if not isinstance(edge, ChildEdge):
                raise TypeError("non-discrete coarse frontier")
            row = lower.rows[edge.source][edge.row_id]
            key = edge.label, edge.duration
            p = row.law.get(key, 0)
            if p <= 0:
                raise AssertionError("unbacked child edge")
            evidence = row.front.get(key)
            if evidence:
                src.extend([i] * len(evidence))
                handles.extend(evidence)
                weights.extend(evidence.values())
                denominators.extend([p] * len(evidence))
        if not handles:
            return {}
        shares = np.asarray(list(masses.values()))[src] * weights / denominators
        masses = aggregate(handles, shares)
    return masses


def transition(g, i, edge):
    label = edge[0]
    target = g.resolve(i, label)
    kind, key = target
    if kind in ("known", "unknown"):
        point = g.points[key] if kind == "known" else key
        v = g.regions.anchor(point)
        if v is not None:
            event = GOAL if v == 1 else FAIL if v == -1 else ("anchor", v)
            token = ("region", g.regions.center(point)) if v > 0 else None
            return event, token
    return target, None
