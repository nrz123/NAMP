"""独立于规划器的真实状态路径、格内积分和换档后缀核查。"""

from collections import Counter, defaultdict
from functools import lru_cache
from math import ceil, floor, prod

from benchmarks.endurance_inventory import survival
from benchmarks.root_audit import horizons
from experiments.horizon_audit import Buffer, command
from namp.coordinates import nearest_vertex, project

ENV = Buffer(0)
CODES = tuple(map(command, ENV.actions))
EPS = 1e-10


def advance(s, a, z=0):
    return (*ENV.advance(*s, a / 2, z), s[2] + 1)


@lru_cache(None)
def tables():
    return (*horizons(ENV), survival())


def safe_suffix(s, a):
    _, late, _ = tables()
    if late[s][CODES.index(a)] is not None:
        return None
    actions = []
    while s[2] < ENV.limit:
        actions.append(a)
        s = advance(s, a)
        assert not ENV.event(s)
        if s[2] < ENV.limit:
            a = CODES[late[s].index(None)]
    return actions


def snap(frame, s):
    return nearest_vertex(frame.local(s))


def grid_point(frame, s, levels):
    k = snap(frame, s)
    for lower, upper in zip(levels, levels[1:]):
        k = project(k, lower["exp"], upper["exp"])
    return k


def source(levels, i):
    for g in reversed(levels[1:]):
        i = g["origin"][i]
        if i is None:
            return None, None
    return levels[0]["origin"][i], i


def supported(edges, dst, event):
    return any(
        pos is not None and tuple(pos) == dst and flag == event and m > 0
        for pos, flag, m in edges
    )


def horizon(levels, frame, s, *, allow_inferred_root=False):
    """按实际展开层对齐，格点命中且该条边具有相符事件，方可计数。"""
    g = levels[-1]
    rows = {tuple(g["points"][i]): (i, d, edges) for i, d, _, _, edges in g["rows"]}
    raw = max(d for i, d, edges in rows.values())
    first, _ = source(levels, g["root"])
    # R178 允许间接来源落在下层插值点。此时直接可重放前缀为零。
    assert first is not None or allow_inferred_root

    def check(mode):
        live = {s}
        for dep in range(1, raw + 1):
            nxt = set()
            found = False
            why = "outside"
            for state in live:
                k = grid_point(frame, state, levels)
                if k not in rows or rows[k][1] != dep:
                    continue
                i, d, edges = rows[k]
                a, fine_id = source(levels, i)
                if a is None and mode != "optimistic":
                    why = "interpolated"
                    continue
                if mode == "aligned" and tuple(levels[0]["points"][fine_id]) != snap(
                    frame, state
                ):
                    why = "source"
                    continue
                why = "unsupported"
                for cmd in CODES if a is None else [a]:
                    y = advance(state, cmd)
                    ev = ENV.event(y)
                    if supported(edges, grid_point(frame, y, levels), ev):
                        found = True
                        if not ev and y[2] < ENV.limit:
                            nxt.add(y)
            if not found:
                return dep - 1, why
            if not nxt:
                return dep, "terminal"
            live = nxt
        return raw, "end"

    direct, reason = check("direct")
    strict = check("aligned")[0] if len(levels) > 1 else direct
    best = check("optimistic")[0] if len(levels) > 1 else direct
    assert 0 <= strict <= direct <= best <= raw
    return dict(
        first=first,
        raw=raw,
        direct=direct,
        aligned=strict,
        optimistic=best,
        reason=reason,
        fail=g["fail"],
    )


def intervals(center, width, bound):
    """按整数舍入边界和终止边界切分，输出有效源坐标的区间质量。"""
    left, right = center - width / 2, center + width / 2
    for v in range(floor(left) - 1, ceil(right) + 2):
        w = min(right, v + 0.5, bound) - max(left, v - 0.5, -bound)
        if w > 0:
            yield v, w / width


def distribution(frame, s, cmd):
    center = frame.physical(snap(frame, s))
    valid = [list(intervals(center[j], frame.h[j], ENV.bounds[j])) for j in range(2)]
    mass = Counter()
    for x, p in valid[0]:
        for y, q in valid[1]:
            z = advance((x, y, s[2]), cmd)
            mass[None if ENV.event(z) else z] += p * q
    absorbed = 1 - prod(sum(v for _, v in items) for items in valid)
    assert absorbed >= -EPS
    mass[None] += max(absorbed, 0.0)
    assert abs(sum(mass.values()) - 1) < EPS
    return mass, max(absorbed, 0.0)


def quantization(frame, s, cmd, samples):
    law, absorbed = distribution(frame, s, cmd)
    y = advance(s, cmd)
    truth = None if ENV.event(y) else y
    observed = Counter()
    for group in samples:
        for v in group:
            observed[None if ENV.event(v) else tuple(v)] += 0.5 / len(group)
    assert abs(sum(observed.values()) - 1) < EPS

    def grid(x):
        return None if x is None else snap(frame, x)

    def bias(k):
        n = sum(m for z, m in law.items() if z is not None)
        if truth is None or n < EPS:
            return None
        return sum(m * z[k] for z, m in law.items() if z is not None) / n - truth[k]

    return dict(
        mismatch=1 - law[truth],
        sample_miss=1 - observed[truth],
        grid_error=sum(p for z, p in law.items() if grid(z) != grid(truth)),
        event_error=abs(law[None] - int(truth is None)),
        absorbed=absorbed,
        tv=0.5 * sum(abs(observed[z] - law[z]) for z in observed.keys() | law.keys()),
        dx=bias(0),
        dy=bias(1),
    )


def switching(fine, frame, start):
    """按原前向质量定位首次改选。独立检查物理状态能否经相同前缀到达。"""
    pts = list(map(tuple, fine["points"]))
    rows = {pts[i]: (d, a, b, edges) for i, d, a, b, edges in fine["rows"]}

    def flips(row):
        d, a, b, _ = row
        return d > 1 and a != b

    @lru_cache(None)
    def suffix(k):
        dep, _, _, edges = rows[k]
        return sum(
            p
            * (
                int(e == -1)
                if e or dst is None
                else suffix(tuple(dst))
                if tuple(dst) in rows and rows[tuple(dst)][0] == dep + 1
                else 0
            )
            for dst, e, p in edges
        )

    root = snap(frame, start)
    assert abs(suffix(root) - fine["fail"]) < EPS
    nominal = {}
    actual = defaultdict(Counter)
    for noise in (False, True):
        live = {start: 1.0}
        for layer in range(1, max(v[0] for v in rows.values()) + 1):
            nxt = Counter()
            for s, m in live.items():
                k = snap(frame, s)
                if k not in rows or rows[k][0] != layer:
                    continue
                if flips(rows[k]):
                    if noise:
                        actual[k][s] += m
                    else:
                        nominal[k] = s
                    continue
                _, a, _, edges = rows[k]
                for z, w in zip(ENV.shocks, ENV.probabilities) if noise else [(0, 1.0)]:
                    t = advance(s, a, z)
                    if (
                        not ENV.event(t)
                        and t[2] < ENV.limit
                        and supported(edges, snap(frame, t), 0)
                    ):
                        nxt[t] += m * w
            live = nxt
            if not live:
                break
    flow = Counter({root: 1.0})
    switched = []
    kept = 0.0
    _, late, safe = tables()
    for k, row in sorted(rows.items(), key=lambda x: x[1][0]):
        dep, a, b, edges = row
        if not flow[k]:
            continue
        if flips(row):
            weight = flow[k] * suffix(k)
            if not weight:
                continue
            s = nominal.get(k)
            j, h = CODES.index(a), CODES.index(b)
            record = dict(
                layer=dep,
                point="/".join(map(str, k)),
                before=a,
                after=b,
                mass=weight,
                reachable=int(s is not None),
                state=None,
                old_safe=None,
                new_safe=None,
                example=None,
                arrival=sum(actual[k].values()),
                safe_old=0.0,
                safe_new=0.0,
                certain=0.0,
                possible=0.0,
                gain=0.0,
                harm=0.0,
            )
            if s is not None:
                witness = safe_suffix(s, b)
                record.update(
                    state="/".join(map(str, s)),
                    old_safe=int(late[s][j] is None),
                    new_safe=int(witness is not None),
                    example=None if witness is None else "/".join(map(str, witness)),
                )
            for t, w in actual[k].items():
                n = 5 ** (ENV.limit - t[2])
                u, v = safe[t][j], safe[t][h]
                record["safe_old"] += w * u / n
                record["safe_new"] += w * v / n
                record["certain"] += w * int(v == n)
                record["possible"] += w * int(v > 0)
                record["gain"] += w * int(v > u)
                record["harm"] += w * int(v < u)
            switched.append(record)
            continue
        for dst, ev, p in edges:
            if ev == -1:
                kept += flow[k] * p
            elif (
                not ev
                and dst is not None
                and tuple(dst) in rows
                and rows[tuple(dst)][0] == dep + 1
            ):
                flow[tuple(dst)] += flow[k] * p
    assert abs(kept + sum(r["mass"] for r in switched) - fine["fail"]) < EPS
    assert sum(r["arrival"] for r in switched) <= 1 + EPS
    return switched
