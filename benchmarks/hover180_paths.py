"""独立于决策，在名义动力学上核对每一层的连续前缀。"""

import numpy as np

from namp.coordinates import nearest_vertex, project


def key(frame, levels, s):
    k = nearest_vertex(frame.local(s))
    for lo, hi in zip(levels, levels[1:]):
        k = project(k, lo["exp"], hi["exp"])
    return k


def command(levels, i):
    for g in reversed(levels[1:]):
        i = g["src"][i]
        if i is None:
            return None, None
    return tuple(levels[0]["points"][i]), levels[0]["src"][i]


def horizon(env, frame, levels, act):
    g = levels[-1]
    by = {tuple(g["points"][i]): (i, d, edges) for i, d, edges in g["rows"]}
    assert len(by) == len(g["rows"])
    raw = max((d for _, d, _ in g["rows"]), default=0)
    root = key(frame, levels, env.s)
    assert tuple(g["points"][g["root"]]) == root
    left = min(raw, env.limit - env.steps)
    direct = strict = same = 0
    s = env.s
    stop = "limit"
    for d in range(1, left + 1):
        block = by.get(key(frame, levels, s))
        if not block or block[1] != d:
            stop = "no_row"
            break
        i, _, edges = block
        source, a = command(levels, i)
        if a is None:
            stop = "inferred"
            break
        if d == 1:
            same = int(np.allclose(a, act, atol=1e-7, rtol=0))
        aligned = source == nearest_vertex(frame.local(s))
        s = env.transition(s, a)
        flag = env.event(s)
        dst = key(frame, levels, s)
        if not any(
            p > 0 and ev == flag and y is not None and tuple(y) == dst for y, ev, p in edges
        ):
            stop = "unsupported"
            break
        direct = d
        if aligned and strict == d - 1:
            strict = d
        if flag:
            stop = "terminal"
            break
    # 辅助量。沿概率最大的边开放环重放，允许偏离格点，不在下一步重新选路径。
    s = env.s
    k = root
    near = loose = 0
    for d in range(1, left + 1):
        if k not in by or by[k][1] != d:
            break
        i, _, edges = by[k]
        _, a = command(levels, i)
        if a is None or not edges:
            break
        y, ev, m = max(edges, key=lambda v: v[2])
        if y is None or m <= 0:
            break
        s = env.transition(s, a)
        if ev != env.event(s):
            break
        k = tuple(y)
        center = frame.physical([v * 2**x for v, x in zip(k, g["exp"], strict=True)])
        err = np.max(abs(s - center) / env.scales)
        if err > 0.25:
            break
        loose = d
        if near == d - 1 and err <= 0.1:
            near = d
        if ev:
            break
    points = levels[0]["points"]
    mapped = {tuple(k) for k in points}
    for lo, hi in zip(levels, levels[1:]):
        mapped = {project(k, lo["exp"], hi["exp"]) for k in mapped}
    return dict(
        raw=raw,
        direct=direct,
        strict=strict,
        same=same,
        executed=same * strict,
        stop=stop,
        near=near,
        loose=loose,
        points=len(g["points"]),
        expanded=len(by),
        fine=len(points),
        merged=len(points) - len(mapped),
        extra=len(g["points"]) - len(mapped),
        maxed=int(min(g["exp"]) == 3),
    )
