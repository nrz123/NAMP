"""Offline donor attribution. No dynamics calls, controls or writes to graph rows."""

from collections import Counter
from math import isclose

from experiments.hover184_trace import regional_pack
from namp.abstraction import _interpolate
from namp.coordinates import neighbor_weights, project, shift
from namp.graph import DEAD, FAIL, GOAL, PRUNED, UNKNOWN, event_of, move


def mapped(label, point, lower, upper):
    if label[0] != "delta":
        return label
    src = project(point, lower, upper)
    dst = project(shift(point, label[1]), lower, upper)
    return DEAD if src == dst and event_of(label) is None else move(src, dst, event_of(label))


def borrowed(label):
    if event_of(label) not in (FAIL, GOAL):
        return label
    return ("delta", label[1], UNKNOWN) if label[0] == "delta" else UNKNOWN


class Provenance:
    """Track the original fine command behind each fraction of a mixed law."""

    def __init__(self):
        self.parents = {}
        self.previous = None

    def borrow(self, p, g, target, selected):
        row = _interpolate(p, g, target, selected)
        ids, weights = neighbor_weights(g.points, target, p.c.nearest_g)
        # Freeze the actual selected neighbors at insertion, before reassembly.
        self.parents[id(row)] = [
            (g.rows[i][selected[i]], w) for i, w in zip(ids, weights, strict=True)
        ]
        return row

    def decompose(self, row):
        graph, previous = self.previous
        masses = Counter()
        if row.action[0] == "abstract":
            i = row.action[1]
            for (lab, src), prob in previous[i].items():
                masses[mapped(lab, graph.points[i], graph.exp, self.current), src] += prob
        else:
            assert row.action[0] == "interpolated"
            for donor, weight in self.parents[id(row)]:
                for (lab, src), prob in self.decompose(donor).items():
                    masses[borrowed(lab), src] += prob * weight
        return masses

    def pack(self, g, z):
        result = regional_pack(g, z)
        self.current = g.exp
        chosen = [rows[j] for rows, j in zip(g.rows, z["selected"], strict=True)]
        if g.source_exp is None:
            components = []
            for i, row in enumerate(chosen):
                ((lab, h),) = row.law
                assert h == 1 and row.law[lab, h] == 1
                components.append({(lab, i): 1.0})
        else:
            components = [self.decompose(row) for row in chosen]
        self.previous = g, components
        result["mass"] = []
        result["parts"] = []
        for i, _, edges in result["rows"]:
            row = chosen[i]
            result["mass"].append(z["arrivals"][i])
            indices = {}
            for j, (edge, (lab, h)) in enumerate(zip(edges, row.prob, strict=True)):
                assert h == 1
                indices[lab] = j
                # UNKNOWN on a borrowed terminal displacement is not a live edge.
                if event_of(lab) == UNKNOWN:
                    edge[1] = 5
            parts, totals = [], Counter()
            for (lab, src), prob in components[i].items():
                j = indices[lab] if lab in indices else indices[PRUNED]
                totals[j] += prob
                parts.append((j, src, prob))
            assert all(
                isclose(totals[j], edge[2], abs_tol=1e-12) for j, edge in enumerate(edges)
            )
            result["parts"].append(parts if row.inferred else [])
        return result
