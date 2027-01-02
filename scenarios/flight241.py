"""Estimate entry velocity from the current decision's verified flight predictions."""

import numpy as np

from .flight240 import DistantFlight


class EntryFlight(DistantFlight):
    @staticmethod
    def footprint(box):
        return box.lo[:3], box.hi[:3]

    @staticmethod
    def speeds(box):
        return box.lo[6:9], box.hi[6:9]

    @staticmethod
    def entry_support(paths, boxes, h):
        """One closest safe endpoint per path and target. Prefer the first actual entry."""
        if not paths:
            return np.zeros(len(boxes)), np.full(len(boxes), 0.5)
        lo = np.asarray([b.lo for b in boxes])
        hi = np.asarray([b.hi for b in boxes])
        x = np.concatenate(paths)
        pos = x[None, :, :3]
        delta = np.maximum(0, np.maximum(lo[:, None, :3] - pos, pos - hi[:, None, :3])) / h[:3]
        d2 = np.sum(delta**2, axis=-1)
        inside = np.all((lo[:, None, :3] <= pos) & (pos < hi[:, None, :3]), axis=-1)
        # Exact entry outranks touching an exclusive upper face.
        cost = np.where(inside, -1.0, d2)
        which = np.arange(len(boxes))
        total = np.zeros(len(boxes))
        correct = np.zeros(len(boxes))
        start = 0
        for path in paths:
            end = start + len(path)
            j = cost[:, start:end].argmin(axis=1) + start
            weight = np.exp(-2 * d2[which, j])
            v = x[j, 6:9]
            hit = np.all((lo[:, 6:9] <= v) & (v < hi[:, 6:9]), axis=1)
            total += weight
            correct += weight * hit
            start = end
        return total, (correct + 0.5) / (total + 1)
