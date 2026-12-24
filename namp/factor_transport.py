"""Sparse, action-conditioned propagation on three free-body probability graphs."""

from dataclasses import dataclass

import numpy as np

from .conditional import GroupCoarse
from .graph import GOAL, event_of
from .markov import Blocks, MarkovGraph
from .propagation import Frontier, reduce_columns, transition


@dataclass(frozen=True)
class Marginal:
    """Independent active vertices, plus the index of each supported source link."""

    vertices: tuple
    parent: dict
    mass: tuple
    conditional: dict

    @classmethod
    def build(cls, points, masses):
        ids, parent, weights = {}, {}, []
        for node, point in points.items():
            key = ids.setdefault(point, len(ids))
            if key == len(weights):
                weights.append(0.0)
            parent[node] = key
            weights[key] += masses[node]
        conditional = {
            node: masses[node] / weights[key] if weights[key] else 0.0
            for node, key in parent.items()
        }
        return cls(tuple(ids), parent, tuple(weights), conditional)

    def expand(self, sources, probability, destinations):
        # One sparse conditional row per active vertex. Each route keeps its
        # source/control/outcome identity, even when its local edge is shared.
        ids, columns, rows = {}, [], {}
        flows = []
        for node, p, point in zip(sources, probability, destinations, strict=True):
            src = self.parent[node]
            dst = ids.setdefault(point, len(ids))
            columns.append(dst)
            prior = self.mass[src]
            conditional = self.conditional[node] * p
            rows[src, dst] = rows.get((src, dst), 0.0) + conditional
            flows.append(prior * conditional)
        # The row can sum to less than one. Absorbing branches have left the graph.
        out = np.zeros(len(ids))
        for (src, dst), p in rows.items():
            out[dst] += self.mass[src] * p
        return Expansion(
            tuple(ids), rows, np.asarray(columns, dtype=np.intp), np.asarray(flows), out
        )


@dataclass(frozen=True)
class Expansion:
    vertices: tuple
    rows: dict
    columns: np.ndarray
    flows: np.ndarray
    mass: np.ndarray

    def retain(self, routes):
        # Repeated, terminal and non-admitted branches do not seed the next
        # layer. The surviving graph carries its own masses and conditional
        # source memberships, independent of the flat first-arrival ledger.
        points, mass = {}, {}
        for j, dst in enumerate(routes):
            if dst is not None:
                points[dst] = self.vertices[self.columns[j]]
                mass[dst] = mass.get(dst, 0.0) + float(self.flows[j])
        return Marginal.build(points, mass)


def _condition(parent_mass, parent, flow):
    """Apply the child distribution inside each parent, retaining stopped mass."""
    total = reduce_columns(parent, flow, len(parent_mass))
    if np.any((total == 0) & (parent_mass > 0)):
        raise ArithmeticError("unmatched positive conditional support")
    scale = np.divide(
        parent_mass, total, out=np.zeros_like(total, dtype=float), where=total > 0
    )
    return flow * scale[parent]


def _ids(keys):
    table = {}
    return np.asarray([table.setdefault(k, len(table)) for k in keys], dtype=np.intp), table


@dataclass(frozen=True)
class ActiveGroups:
    """A new snapshot per layer, so incremental replay cannot mutate old frontiers."""

    x: Marginal
    v: Marginal
    r: Marginal

    @classmethod
    def build(cls, support, masses):
        return cls(
            *(Marginal.build({i: b[k] for i, b in support.items()}, masses) for k in range(3))
        )

    def advance(self, sources, probability, destinations):
        x, v, r = (
            group.expand(sources, probability, [b[k] for b in destinations])
            for k, group in enumerate((self.x, self.v, self.r))
        )
        # A route is one physical control or a specific outcome of one
        # abstract control. The same ordinal is used by every projection.
        rv, pairs = _ids(zip(r.columns, v.columns, strict=True))
        pair_r = np.fromiter((i for i, _ in pairs), dtype=np.intp)
        rv_mass = _condition(r.mass, pair_r, reduce_columns(rv, v.flows, len(pairs)))
        flows = _condition(rv_mass, rv, x.flows)
        # Only supported paths may be rejoined. Distinct routes reaching the
        # same triple are summed by Frontier after conditional propagation.
        return (x, v, r), flows


class FactorFrontier(Frontier):
    """Forward policy on block graphs. Keep the existing first-hit/stop ledger."""

    def __init__(self, g, chain):
        self.nodes = list(chain.mass)
        self.stats = stats = g.group_stats
        active = getattr(chain, "active_groups", None)
        if active is None:
            active = ActiveGroups.build(
                {i: Blocks.split(g.points[i]) for i in self.nodes}, chain.mass
            )
        self.targets, self.handles, self.blocks = [], [], {}
        src, col, data, backing, requests = [], [], [], [], []
        routes, sources, probability, destinations = [], [], [], []
        ids = {}
        fine = g.source_exp is None
        for k, i in enumerate(self.nodes):
            # Expand the original control rows, before mixing their endpoints.
            for a, row in enumerate(g.rows[i]):
                w = float(g.weights[i, a])
                if not w:
                    continue
                for edge, p in row.prob.items():
                    if not p:
                        continue
                    label = edge[0]
                    event = event_of(label)
                    if fine and event is None and not g.regions.field.anchors:
                        blocks = label[1]
                        target = None
                    else:
                        target, token = transition(g, i, edge)
                        if token is not None:
                            chain.anchors.add(token)
                        if target == GOAL:
                            chain.anchors.update(row.anchors)
                        if target[0] in ("known", "unknown"):
                            point = g.points[target[1]] if target[0] == "known" else target[1]
                            blocks = Blocks.split(point)
                        else:
                            blocks = None
                    if blocks is not None:
                        routes.append(len(data))
                        sources.append(i)
                        probability.append(w * p)
                        destinations.append(blocks)
                        if edge in row.front:
                            for handle, share in row.front[edge].items():
                                backing.append(len(data))
                                self.handles.append(handle)
                                requests.append(chain.mass[i] * w * share)
                    key = blocks if blocks is not None else target
                    j = ids.setdefault(key, len(ids))
                    if j == len(self.targets):
                        self.targets.append(target)
                        if blocks is not None:
                            self.blocks[j] = blocks
                    src.append(k)
                    col.append(j)
                    data.append(chain.mass[i] * w * p if blocks is None else 0.0)

        self.groups, linked = active.advance(sources, probability, destinations)
        self.route_columns = [col[k] for k in routes]
        self.source = np.asarray(src, dtype=np.intp)
        self.col = np.asarray(col, dtype=np.intp)
        self.data = np.asarray(data)
        self.data[np.asarray(routes, dtype=np.intp)] = linked
        self.mass = reduce_columns(self.col, self.data, len(self.targets))
        self.backing = np.asarray(backing, dtype=np.intp)
        self.requests = np.asarray(requests)
        # Only now resolve the linked support against the physical node budget.
        if fine:
            for j, blocks in self.blocks.items():
                self.targets[j] = g.resolve(None, ("groups", blocks))
        stats["factor_frontiers"] += 1
        stats["fine_factor_layers" if fine else "coarse_factor_layers"] += 1
        stats["conditional_routes"] += len(routes)
        stats["linked_targets"] += len(self.blocks)
        for name, group in zip(("x", "v", "r"), self.groups, strict=True):
            stats[name + "_vertices"] += len(group.vertices)
            stats[name + "_edges"] += len(group.rows)

    def propagate(self, chain, added):
        super().propagate(chain, added)
        # The three graph expansions commit only routes allowed by the same
        # admission decision. Never recycle a dropped route into a sibling.
        live = {}
        for j in self.blocks:
            kind, key = self.targets[j]
            dst = key if kind == "known" else added.get(key)
            if dst in chain.mass:
                live[j] = dst
        routes = [live.get(j) for j in self.route_columns]
        chain.active_groups = ActiveGroups(*(group.retain(routes) for group in self.groups))
        if chain.active_groups.x.parent.keys() != chain.mass.keys():
            raise ArithmeticError("lost a live conditional link")


def advance_factors(g, chain, selected, admit):
    if len(chain.layers) == 1:
        root = g.points[g.root]
        fixed = g.regions.anchor(root)
        if fixed is not None:
            chain.events[g.regions._stop(root, fixed, chain, 1.0)] += 1.0
            chain.mass = {}
            return
    frontier = FactorFrontier(g, chain)
    added = admit(g, frontier) if admit is not None else {}
    frontier.propagate(chain, added)


class FactorFine(MarkovGraph):
    advance_matrix = advance_factors

    def search_chart(self, chain):
        chart, projected = super().search_chart(chain)
        projected["physical_sources"] = self, chain
        return chart, projected


class FactorCoarse(GroupCoarse):
    advance_matrix = advance_factors
