"""Coordinated random draws on neighboring faces of a fixed joint grid."""

from random import Random

from .passage import FocusedPassage


class PairedFaces:
    """Project two random cells onto every face of one source box.

    On each nontrivial axis sample an ordered pair without replacement.
    Either member is uniform, and the same two cells can test multiple
    directions when the normal axis has not been coarsened.
    """

    def __init__(self, window, ranges):
        if window.rules.samples != 2:
            raise ValueError("the paired design needs two samples")
        # Identical fine intervals use identical random coordinates throughout
        # this decision. Spatial shifts then preserve the cache key exactly.
        left, right = [], []
        for i, (lo, hi) in enumerate(ranges):
            if lo == hi:
                a = b = lo
            else:
                key = (i, lo, hi)
                if key not in window.draw_pairs:
                    rng = Random(repr((window.seed, key)))
                    a = rng.randint(lo, hi)
                    b = rng.randrange(lo, hi)
                    window.draw_pairs[key] = (a, b + (b >= a))
                a, b = window.draw_pairs[key]
            left.append(a)
            right.append(b)
        self.left, self.right = tuple(left), tuple(right)

    def __call__(self, axis, edge):
        a, b = self.left, self.right
        if a[axis] != edge:
            a = a[:axis] + (edge,) + a[axis + 1 :]
        if b[axis] != edge:
            b = b[:axis] + (edge,) + b[axis + 1 :]
        return (a,) if a == b else (a, b)


class SampledPassage(FocusedPassage):
    def face_controls(self, planner):
        return planner.probe_actions
