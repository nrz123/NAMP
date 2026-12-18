"""Coordinates used by the planner. Every scale is a unit integer lattice.

The physical chart is deliberately confined to FineFrame and the dynamics
boundary; coarse operations require only local integers and dyadic exponents.
"""

from dataclasses import dataclass
from numbers import Integral

import numpy as np


def integer_vector(values, dimension=None):
    """Reject floats (including 1.0), bools, and mismatched dimensions."""
    v = tuple(values)
    if dimension is not None and len(v) != dimension:
        raise ValueError("lattice vector dimension mismatch")
    if v and all(type(x) is int for x in v):
        return v
    if not v or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral) for x in v):
        raise ValueError("lattice coordinate must be integer in current grid units")
    return tuple(int(x) for x in v)


def exponent(values, dimension=None):
    v = integer_vector(values, dimension)
    if any(x < 0 for x in v):
        raise ValueError("negative scale exponent")
    return v


def nearest_vertex(u):
    v = np.asarray(u, float)
    if v.ndim != 1 or not v.size or not np.isfinite(v).all():
        raise ValueError("invalid continuous lattice coordinate")
    # Python int avoids int64 wraparound; ties go toward positive infinity.
    return tuple(map(int, np.floor(v + 0.5)))


def offset(src, dst):
    a = integer_vector(src)
    b = integer_vector(dst, len(a))
    return tuple(y - x for x, y in zip(a, b))


def shift(src, delta):
    a = integer_vector(src)
    b = integer_vector(delta, len(a))
    return tuple(x + y for x, y in zip(a, b))


def project(point, from_exp, to_exp):
    """Exact half-up projection on the next local lattice, never physical."""
    k = integer_vector(point)
    a = exponent(from_exp, len(k))
    b = exponent(to_exp, len(k))
    if any(y < x for x, y in zip(a, b)):
        raise ValueError("projection requires same or coarser scale")
    r = tuple(1 << (y - x) for x, y in zip(a, b))
    return tuple((v + m // 2) // m for v, m in zip(k, r))


def neighbor_weights(points, target, count, eps=1e-9):
    """Use ONLY current-scale lattice Euclidean distances."""
    x = integer_vector(target)
    pts = [integer_vector(p, len(x)) for p in points]
    if not pts or count < 1 or x in pts:
        raise ValueError("neighbor interpolation requires a new lattice point and donors")
    dist = np.array([np.linalg.norm(offset(x, p)) for p in pts])
    ids = sorted(range(len(pts)), key=lambda i: (dist[i], i))[:count]
    w = 1 / (dist[ids] + eps)
    w /= w.sum()
    return ids, w


@dataclass(frozen=True)
class FineFrame:
    """Only finest chart can translate to/from physical feature coordinates."""

    h: tuple
    origin: tuple

    def __init__(self, h, origin):
        h = np.asarray(h, float)
        o = np.asarray(origin, float)
        if (
            h.ndim != 1
            or not h.size
            or h.shape != o.shape
            or not np.isfinite(h).all()
            or not np.isfinite(o).all()
            or np.any(h <= 0)
        ):
            raise ValueError("invalid finest grid chart")
        object.__setattr__(self, "h", tuple(h))
        object.__setattr__(self, "origin", tuple(o))

    def local(self, feature):
        x = np.asarray(feature, float)
        if x.shape != (len(self.h),) or not np.isfinite(x).all():
            raise ValueError("invalid physical feature")
        return (x - np.asarray(self.origin)) / np.asarray(self.h)

    def physical(self, local):
        x = np.asarray(local, float)
        if x.shape != (len(self.h),) or not np.isfinite(x).all():
            raise ValueError("invalid finest local feature")
        return np.asarray(self.origin) + np.asarray(self.h) * x
