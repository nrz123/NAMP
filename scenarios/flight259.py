"""Flight features computed on already integrated feedback paths."""

from math import hypot


def plane(g, origin):
    dx, dy, d = g.bearing(origin)
    r = g.post_radius
    along = [
        (x - origin[0]) * dx + (y - origin[1]) * dy
        for x, y in g.posts
        if abs((y - origin[1]) * dx - (x - origin[0]) * dy) < r + 1.1
    ]
    near = min((v for v in along if -r < v < d), default=None)
    return dx, dy, None if near is None else min(d, near + r)


def passed(origin, xyz, section):
    dx, dy, limit = section
    return limit is None or (xyz[0] - origin[0]) * dx + (xyz[1] - origin[1]) * dy >= limit


def features(g, origin, states, left, event):
    """The last state can be a failure. No post-terminal extrapolation."""
    n = len(states)
    assert 0 < n <= left
    dx, dy, dist = g.bearing(origin)
    section = plane(g, origin)
    gap0 = gap = 1.0
    nearest = times = 0
    clear = False
    for t, x in enumerate(states, 1):
        m = g.wall_gap(x)
        if not clear:
            gap0 = min(gap0, m)
        if m < gap:
            gap = m
            nearest = t
        times += int(m < 0.15)
        if not clear and not (event < 0 and t == n):
            clear = passed(origin, x, section)
    final = states[-1]
    return tuple(
        map(
            float,
            (
                1,
                event == 1,
                event < 0,
                min(0.5, max(-0.2, gap)),
                min(0.5, max(-0.2, gap0)),
                min(times, 6),
                nearest / 10,
                clear,
                section[2] is None,
                max(-1, g.margin(final)),
                min(4, left - n),
                left / 16,
                dist / 4,
                hypot(origin[6], origin[7]),
                (dx * origin[7] - dy * origin[6]) ** 2,
                min(1, g.wall_gap(origin)),
                len(g.posts) > 6,
                min(1, abs(g.goal[2] - origin[2])),
                gap < 0.06,
                gap < 0.15,
            ),
        )
    )


def forecast(values):
    """Categorical terminal risks and a separate model of the next section."""
    from math import exp

    from .flight259_weights import WEIGHTS

    logits = [sum(x * w[k] for x, w in zip(values, WEIGHTS, strict=True)) for k in range(4)]
    peak = max(logits[:3])
    weights = [exp(v - peak) for v in logits[:3]]
    total = sum(weights)
    cross = 1.0 if values[8] else 1 / (1 + exp(-max(-60, min(60, logits[3]))))
    return weights[0] / total, weights[1] / total, cross


def outcome(g, origin, path, left, event):
    return forecast(features(g, origin, path, left, event))
