"""Optional R218 filters for soft forward propagation. Value backups stay action-wise."""

from dataclasses import dataclass

import numpy as np

from .graph import PRUNED
from .soft_policy import SoftPolicy


@dataclass(frozen=True)
class FilteredPolicy(SoftPolicy):
    gap: float | None = None
    arrival: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if self.gap is not None and not (0 <= self.gap < np.inf):
            raise ValueError("invalid score gap")
        if not 0 <= self.arrival < 1:
            raise ValueError("invalid arrival threshold")

    def weights(self, scores, iteration):
        z = np.asarray(scores, dtype=float)
        if self.gap is not None:
            threshold = np.max(z, axis=1, keepdims=True) - self.gap
            z = np.where(z >= threshold, z, -np.inf)
        return super().weights(z, iteration)


def prune_arrivals(layer, chain, threshold):
    """Stop small ordinary first arrivals BEFORE admission or frontier backfill.

    Columns already aggregate all incoming paths at this depth. Anchor resolution
    precedes this operation. Removed probabilities enter PRUNED, with no redistribution.
    """
    drop = np.zeros(len(layer.targets), dtype=bool)
    for j in np.flatnonzero(layer.mass < threshold):
        kind, key = layer.targets[j]
        if (kind == "known" and key not in chain.arrivals) or (
            kind == "unknown" and key not in chain.seen_unknown
        ):
            drop[j] = True
            layer.targets[j] = PRUNED
    if drop.any() and layer.handles:
        keep = ~drop[layer.col[layer.backing]]
        layer.handles = [layer.handles[k] for k in np.flatnonzero(keep)]
        layer.requests = layer.requests[keep]
        layer.backing = layer.backing[keep]
