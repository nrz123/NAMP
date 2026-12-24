"""Sparse transport with shared block vertices and explicit conditional support."""

from collections import Counter

import numpy as np

from .graph import GOAL
from .propagation import Frontier, reduce_columns
from .recursive import ValueModel
from .soft_policy import FineMixed


class ConditionalGraph:
    """One frontier, one scale. X -> (V | X) -> (R | X,V).

    Tables contain unnormalised joint masses. Their ratios are conditional
    probabilities. Transmit the numerator directly: no round-off from dividing
    out and multiplying back the same parent mass. Keep stopping events apart.
    """

    def __init__(self):
        self.x, self.v, self.r = {}, {}, {}
        self.xv = {}
        self.links = {}
        self.end = {}
        self.leaves = []
        self.layout = []

    def route(self, graph, target):
        kind, key = target
        if kind not in ("known", "unknown"):
            if target not in self.end:
                self.end[target] = len(self.leaves)
                self.leaves.append(target)
                self.layout.append(None)
            return self.end[target]
        point = graph.points[key] if kind == "known" else key
        groups = getattr(graph, "target_groups", None)
        if groups is None:  # Projected coarse cells and historical point graphs.
            position, velocity, rotation = point[:3], point[6:9], point[3:6] + point[9:]
        else:
            position, velocity, rotation = groups[point]
        x = self.x.setdefault(position, len(self.x))
        v = self.v.setdefault(velocity, len(self.v))
        r = self.r.setdefault(rotation, len(self.r))
        parent = self.xv.setdefault((x, v), len(self.xv))
        link = parent, r
        j = self.links.get(link)
        if j is None:
            j = self.links[link] = len(self.leaves)
            self.leaves.append(target)
            self.layout.append((x, parent, r))
        return j

    def scatter(self, columns, flows):
        # Multiple controls and multiple source cells can reach one supported triple.
        self.joint = reduce_columns(columns, flows, len(self.leaves))
        self.mx = [0.0] * len(self.x)
        self.mxv = [0.0] * len(self.xv)
        self.mr = [0.0] * len(self.r)
        self.mv = [0.0] * len(self.v)
        for (parent, r), j in self.links.items():
            m = float(self.joint[j])
            self.mxv[parent] += m
            self.mr[r] += m
        for (x, v), parent in self.xv.items():
            self.mx[x] += self.mxv[parent]
            self.mv[v] += self.mxv[parent]
        return self.joint

    def factors(self, j):
        x, parent, _ = self.layout[j]
        a, b = self.mx[x], self.mxv[parent]
        return a, b / a if a else 0.0, float(self.joint[j]) / b if b else 0.0


class GroupFrontier(Frontier):
    def __init__(self, g, chain, selected):
        self.factors = f = ConditionalGraph()
        self.stats = g.group_stats
        self.limited = g.limited
        self.nodes = list(chain.mass)
        src, cols, prob, backing, shares = [], [], [], [], []
        self.handles = []
        for k, i in enumerate(self.nodes):
            j = int(selected[i])
            # The inherited mixed row uses exactly one joint Softmax, including
            # the fixed-root passes. Never combine unrelated marginal actions.
            row = g.forward_row(i, j)
            for target, p, front, anchor in g.transitions(i, j):
                if p > 0 and chain.mass[i] > 0:
                    if anchor is not None:
                        chain.anchors.add(anchor)
                    elif target == GOAL:
                        chain.anchors.update(row.anchors)
                if front:
                    backing.extend([len(cols)] * len(front))
                    self.handles.extend(front)
                    shares.extend(front.values())
                src.append(k)
                cols.append(f.route(g, target))
                prob.append(p)
        self.source = np.asarray(src, dtype=np.intp)
        self.col = np.asarray(cols, dtype=np.intp)
        self.targets = f.leaves
        weights = np.asarray(list(chain.mass.values()))[self.source]
        self.data = weights * prob
        self.mass = f.scatter(self.col, self.data)
        self.backing = np.asarray(backing, dtype=np.intp)
        self.requests = weights[self.backing] * shares
        self.stats["factor_frontiers"] += 1
        self.stats["block_vertices"] += len(f.x) + len(f.v) + len(f.r)
        self.stats["pair_links"] += len(f.xv)
        self.stats["triple_links"] += len(f.links)

    def admissions(self):
        arrivals, witnesses = super().admissions()
        if not self.limited:
            return arrivals, witnesses
        # Only the next fine expansion is approximate. Keep one witnessed R
        # per newly reached (X,V) in this layer. All other outgoing mass still
        # goes through Frontier.propagate as stopped, with no redistribution.
        best = {}
        for j, (kind, key) in enumerate(self.targets):
            if kind != "unknown" or not witnesses[key]:
                continue
            _, parent, _ = self.factors.layout[j]
            weight = arrivals[key]
            if parent not in best or weight > best[parent][0]:
                best[parent] = weight, key
        keep = {key for _, key in best.values()}
        allowed = Counter()
        for key, mass in arrivals.items():
            if key in keep:
                allowed[key] = mass
            else:
                self.stats["conditional_skipped"] += 1
                self.stats["conditional_mass"] += mass
        return allowed, witnesses


def advance_grouped(g, chain, selected, admit):
    if len(chain.layers) == 1:
        point = g.points[g.root]
        value = g.regions.anchor(point)
        if value is not None:
            chain.events[g.regions._stop(point, value, chain, 1.0)] += 1.0
            chain.mass = {}
            return
    frontier = GroupFrontier(g, chain, selected)
    added = admit(g, frontier) if admit is not None else {}
    frontier.propagate(chain, added)


class GroupFine(FineMixed):
    advance_matrix = advance_grouped


class GroupCoarse(ValueModel):
    advance_matrix = advance_grouped
