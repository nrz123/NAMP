"""Physical states on the bottom graph. Geometry only at the scale interface."""

from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np

from .conditional import advance_grouped
from .graph import DEAD, FAIL, GOAL, LawRow, LawView, event_of, move
from .recursive import _center_handle, _terminal
from .soft_policy import FineMixed


class StateGraph(FineMixed):
    """Coordinates are unrounded physical features, edges hold absolute successors."""

    def node_key(self, point):
        if len(point) != len(self.exp):
            raise ValueError("wrong feature dimension")
        return tuple(point)

    def _validate_label(self, label, name):
        if label[0] != "state":
            super()._validate_label(label, name)
        elif len(label[1]) != len(self.exp):
            raise ValueError("wrong successor dimension")

    def destination(self, i, label):
        return label[1]

    def action_vectors(self, i):
        return [self.regions.action(self, i, row) for row in self.rows[i]]

    def search_chart(self, chain):
        # C and PUCT keep their old units. Only the first layer reaching a
        # spatial address contributes, and simultaneous arrivals are added.
        cells = [self.regions.center(k) for k in self.points]
        ids = {k: j for j, k in enumerate(dict.fromkeys(cells))}
        arrivals = {}
        for layer in chain["layers"]:
            current = Counter()
            for i, mass in layer.items():
                j = ids[cells[i]]
                if j not in arrivals:
                    current[j] += mass
            arrivals.update(current)
        chart = SimpleNamespace(points=list(ids), exp=self.exp, regions=self.regions)
        return chart, dict(root=ids[cells[self.root]], arrivals=arrivals)

    def coarse_view(self, planner, chain):
        """One geometric child law per visited cell, never one per representative."""
        updates = planner.increment
        sources = defaultdict(list)
        for i, mass in chain["arrivals"].items():
            if mass > 0:
                cell = self.regions.center(self.points[i])
                sources[cell].append((self.groups[i][0], mass))
        updates.sources = sources
        updates.fine_selected = tuple(chain["selected"])
        cells = tuple(sources)
        rows = tuple(updates.law(planner, planner.fine_exp, cell) for cell in cells)
        return LawView(
            planner.fine_exp,
            cells,
            rows,
            cells.index(self.regions.center(self.points[self.root])),
        )


class ConditionalStateGraph(StateGraph):
    advance_matrix = advance_grouped


class StateUpdates:
    """Mixin for the recursive direct engine. The scene provides the motion cache."""

    model_type = StateGraph

    def begin(self):
        super().begin()
        self.sources = {}
        self.fine_selected = ()

    def predict(self, planner, source, actions):
        super().predict(planner, source, actions)
        # The physical oracle already computed each target's address in batch.
        # Retain both representations. Only the unrounded one is a graph key.
        view = planner.regions.view(planner.fine_exp)
        sim = planner.boundary
        for a in actions:
            handle = self.targets[source, a]
            view._centers[sim.node(handle)] = sim.point(handle)

    def successor_label(self, target, point):
        return ("state", point)

    def assemble(self, planner, key, target, edge, impact):
        sim = planner.boundary
        label = event_of(edge[0])
        if label is None:
            point = sim.node(target)
            label = DEAD if point == sim.node(key[0]) else self.successor_label(target, point)
        return super().assemble(planner, key, target, (label, 1), impact)

    def partition_model(self, planner, lower, exp):
        graph = super().partition_model(planner, lower, exp)
        if lower.exp == planner.fine_exp:
            # The consistency check concerns original node choices, even when
            # several physical nodes map to the same geometric source.
            graph.lower_selected_rows = self.fine_selected
        return graph

    def law(self, planner, exp, point):
        if exp != planner.fine_exp:
            return super().law(planner, exp, point)
        key = exp, point
        if key in self.laws:
            planner.metrics["child_law_hits"] += 1
            return self.laws[key]
        sim = planner.boundary
        sources = self.sources.get(point)
        if not sources:
            # An off-chain partition cell has no measured arrival. Evaluate a
            # single realized state, with its exact terminal test and prior.
            sources = [(_center_handle(sim, point), 1.0)]
            planner.metrics["off_chain_leaves"] += 1
        planner.metrics["geometry_leaves"] += 1
        total = sum(w for _, w in sources)
        law = Counter()
        anchors = set()
        for handle, weight in sources:
            child = self._source_law(planner, point, handle)
            anchors.update(child.anchors)
            for edge, p in child.prob.items():
                law[edge] += (weight / total) * p
        result = LawRow(0, law, law, frozenset(anchors))
        self.laws[key] = result
        return result

    def _source_law(self, planner, cell, handle):
        """Pure Q Softmax for one exact starting state, then project endpoints."""
        sim = planner.boundary
        state = sim.node(handle)
        view = planner.regions.view(planner.fine_exp)
        fixed = view.anchor(state)
        if fixed is not None:
            return _terminal(GOAL if fixed > 0 else FAIL)
        active = self.graphs[planner.fine_exp]
        rows = self.representatives(planner, handle)
        scores = np.full(len(rows), -np.inf)
        for j, row in enumerate(rows):
            if not row.stopped:
                # Exact labels are absolute, so off-chain states need no source index.
                scores[j] = sum(view.action(active, None, row))
        if np.all(np.isneginf(scores)):
            return _terminal(DEAD)
        weights = planner.soft_policy.weights(scores[None, :], self.iteration)[0]
        law, anchors = Counter(), set()
        for row, p in zip(rows, weights, strict=True):
            if p:
                target = self.targets[handle, row.action]
                label = move(cell, sim.point(target), event_of(next(iter(row.coefficient))))
                law[label, 1] += float(p)
                anchors.update(row.anchors)
        return LawRow(int(weights.argmax()), law, law, frozenset(anchors))
