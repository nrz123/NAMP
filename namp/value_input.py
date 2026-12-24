"""Current signed regional values on the same sparse rows as the C probabilities."""

import numpy as np
from scipy.sparse import csr_matrix, hstack

from .attention import AttentionPriorC


class ValuePriorC(AttentionPriorC):
    """Two trainable columns. A legacy snapshot keeps every existing coefficient."""

    extra_inputs = 2

    def __init__(self, d, k, seed):
        super().__init__(d, k, seed)
        # Small nonzero projections make both channels active before the next update.
        # A separate stream avoids copying the first two coordinate directions.
        values_rng = np.random.default_rng([seed, 1])
        self.initial_value_rows = values_rng.normal(0, 0.01, (2, self.width))

    def restore_weights(self, weights):
        original = np.asarray(weights["embed"])
        if original.shape == (self.dim + 1, self.width):
            weights = dict(weights, embed=np.vstack((original, self.initial_value_rows)))
        super().restore_weights(weights)


def _current(graph, i):
    fixed = graph.stopped_boundary(i)
    if fixed is not None:
        return min(fixed, 0.0), max(fixed, 0.0)
    item = graph.regions.vector(graph.points[i])
    return item.negative, item.positive


def signed_input(graph, chain, features, matrix):
    """Match sorted full-window indices before any coordinate compression."""
    origin = np.asarray(graph.points[chain["root"]])
    center = np.asarray(features.center)
    positions = {point: i for i, point in enumerate(graph.points)}
    values = np.zeros((matrix.shape[0], 2))
    cells = None
    if "physical_sources" in chain:
        cells = _cell_values(*chain["physical_sources"], graph)
    for j, (index, _) in enumerate(features.entries):
        point = tuple(origin + index - center)
        if cells is not None:
            values[j] = cells[positions[point]]
        else:
            values[j] = _current(graph, positions[point])
    if not np.isfinite(values).all():
        raise ValueError("nonfinite regional value for C")
    # Scale and task tokens come after the spatial rows and carry no regional value.
    return hstack((matrix, csr_matrix(values)), format="csr")


def _cell_values(graph, chain, chart):
    """One conditional expectation per cell, restricted to its first arrival layer."""
    ids = {cell: i for i, cell in enumerate(chart.points)}
    values = {}
    for layer in chain["layers"]:
        weighted = {}
        for i, mass in layer.items():
            point = graph.points[i]
            j = ids[graph.regions.center(point)]
            if j in values or mass <= 0:
                continue
            neg, pos = _current(graph, i)
            a, b, total = weighted.get(j, (0.0, 0.0, 0.0))
            weighted[j] = a + mass * neg, b + mass * pos, total + mass
        for j, (a, b, total) in weighted.items():
            values[j] = a / total, b / total
    return values
