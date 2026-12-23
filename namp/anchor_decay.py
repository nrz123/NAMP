"""Distance priors in physical feature coordinates. No writes or simulated transitions."""

from dataclasses import dataclass
from math import exp, hypot, isfinite


def box_distance(feature, anchor, domain=None):
    """Infimum distance to a box, taking the shortest route across each periodic seam."""
    gaps = []
    for i, (x, lo, hi) in enumerate(zip(feature, anchor.lower, anchor.upper, strict=True)):
        gap = max(lo - x, x - hi, 0.0)
        if domain is not None and i in domain.periodic:
            a, b = domain.intervals[i]
            period = b - a
            gap = min(
                gap,
                max(x + period - hi, lo - x - period, 0.0),
                max(lo - x + period, x - period - hi, 0.0),
            )
        gaps.append(gap)
    return hypot(*gaps)


@dataclass(frozen=True)
class AnchorDecay:
    """Independent e-folding lengths of positive and negative anchors."""

    positive: float = 1.0
    negative: float = 1.0

    def __post_init__(self):
        if not all(isfinite(x) and x > 0 for x in (self.positive, self.negative)):
            raise ValueError("anchor decay lengths must be finite and positive")

    def parts(self, feature, anchors, distances, domain):
        # A scenario supplies (unsigned distance, signed value) for special
        # shapes. Later boxes win equal-distance ties, as in anchor lookup.
        nearest = {}
        if distances is not None:
            for d, value in distances(feature):
                if not (isfinite(d) and d >= 0 and isfinite(value)):
                    raise ValueError("invalid anchor distance or value")
                if value:
                    sign = value > 0
                    if sign not in nearest or d < nearest[sign][0]:
                        nearest[sign] = d, value
        for a in reversed(anchors):
            if a.value:
                d = box_distance(feature, a, domain)
                sign = a.value > 0
                if sign not in nearest or d < nearest[sign][0]:
                    nearest[sign] = d, a.value
        dp, vp = nearest.get(True, (0.0, 0.0))
        dn, vn = nearest.get(False, (0.0, 0.0))
        return vp * exp(-dp / self.positive), vn * exp(-dn / self.negative)
