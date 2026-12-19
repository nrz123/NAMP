"""Coordinates used by the planner. Every scale is a unit integer lattice.

The physical chart is deliberately confined to FineFrame and the dynamics
boundary; coarse operations require only local integers and dyadic exponents.
"""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.spatial.distance import cdist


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


# 各维分别取最近整数。半格平局统一朝正方向，例如 −0.5 取 0，0.5 取 1。
def nearest_vertex(u):
    v = np.asarray(u, float)
    if v.ndim != 1 or not v.size or not np.isfinite(v).all():
        raise ValueError("invalid continuous lattice coordinate")
    # 转成 Python 整数，避免后续格点运算因 int64 溢出而绕回。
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
    # 每维单独换算格长。指数从 0 增到 2 时，一个粗格长相当于四个细格长。
    # 细坐标 6 对应粗坐标 1.5，按半格朝正方向的规则投到 2。
    r = tuple(1 << (y - x) for x, y in zip(a, b))
    return tuple((v + m // 2) // m for v, m in zip(k, r))


def neighbor_weights(points, target, count, eps=1e-9):
    """Use ONLY current-scale lattice Euclidean distances."""
    x = integer_vector(target)
    pts = [integer_vector(p, len(x)) for p in points]
    if not pts or count < 1 or x in pts:
        raise ValueError("neighbor interpolation requires a new lattice point and donors")
    # 先用整数相减，避免远离原点时浮点舍入抹掉相邻格点的差。等距时保留原顺序。
    delta = np.asarray(pts, dtype=object) - x
    dist = cdist(np.zeros((1, len(x))), delta.astype(float))[0]
    ids = np.argsort(dist, kind="stable")[:count].tolist()
    # 距离越近，借用该点规律的权重越大。这里归一化的是邻居权重。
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
        # local 和 physical 互为逆变换，只有最细尺度在物理单位和格长单位间转换。
        return (x - np.asarray(self.origin)) / np.asarray(self.h)

    def physical(self, local):
        x = np.asarray(local, float)
        if x.shape != (len(self.h),) or not np.isfinite(x).all():
            raise ValueError("invalid finest local feature")
        return np.asarray(self.origin) + np.asarray(self.h) * x
