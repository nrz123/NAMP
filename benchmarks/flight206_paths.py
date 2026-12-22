"""Common exit clock for state, position and goal-axis accuracy. Pure offline replay."""

from collections import Counter

import numpy as np

from benchmarks.flight198_motion import cell
from benchmarks.flight204_motion import compress, ordinary
from benchmarks.flight204_span import map_word
from experiments.flight206_run import cap

AXES = ("state", "xyz", "axis")
FIELDS = (
    "attempts",
    "state",
    "xyz",
    "axis",
    "moving",
    "moving_hit",
    "axis_error",
    "xyz_error",
    "xyz_radius",
    "forward_count",
    "forward_hit",
    "sign_hit",
)


def forward(e):
    index = int(np.argmax(np.abs(e.goal)))
    return index, int(np.sign(e.goal[index]))


def simulate(e, frame, path):
    """Continue after prediction errors for marginal hits. Never reset a physical state."""
    exps = path["exp"]
    s = e.s.copy()
    src = cell(frame, exps, s)
    assert src == tuple(path["root"])
    j, sign = forward(e)
    t = 0
    predicted = src
    for target, ev, _, action, borrowed in path["modal"]:
        if t == e.limit or target is None or ev not in (-1, 0, 1):
            break
        before = t
        while t < e.limit:
            s = np.asarray(e.transition(s, action))
            s[6:9] += e.wind[t]
            t += 1
            dst = cell(frame, exps, s)
            actual = e.event(s)
            if actual or dst != src:
                break
        match = bool((actual or dst != src) and actual == ev)
        target = tuple(target)
        hits = (
            match and dst == target,
            match and dst[:3] == target[:3],
            match and dst[j] == target[j],
        )
        moving = target[j] != predicted[j]
        center = frame.physical(np.array(target) * (1 << np.array(exps[-1])))
        errors = (abs(s[j] - center[j]), np.linalg.norm(s[:3] - center[:3]))
        toward = sign * (target[j] - predicted[j]) > 0
        yield (
            predicted,
            t,
            before,
            hits,
            moving,
            borrowed,
            sign * (s[j] - e.s[j]),
            ev,
            actual,
            errors,
            toward,
            match,
            bool(match and np.sign(target[j] - predicted[j]) == np.sign(dst[j] - src[j])),
        )
        if actual or ev:
            break
        src = dst
        predicted = target


def positions(e, frame, path):
    j, sign = forward(e)
    unit = frame.h[j] * (1 << path["exp"][-1][j])
    # Measure progress against the actual start, exclude root and failures.
    best = 0.0
    for y, ev, *_ in path["modal"]:
        if y is None or ev not in (0, 1):
            break
        best = max(best, sign * (frame.origin[j] + unit * y[j] - e.s[j]))
        if ev:
            break
    return best


def counters():
    return Counter({k: 0 for k in FIELDS})


def tally(e, frame, path, events, costs, arm, level):
    restored = set(map(tuple, path["restored"]))
    inserted = set(map(tuple, path["inserted"]))
    coarse = level > 0
    assert not restored.intersection(inserted)
    used = len(inserted) + len(restored)
    assert used <= cap(arm)
    assert not restored or "restore" in arm
    assert not used or coarse
    q = Counter()
    q["chains"] = 1
    q["blocked"] = int(path["root_code"] == -1)
    q["restored"] = len(restored)
    q["inserted"] = len(inserted)
    q["at_cap"] = int(coarse and used == cap(arm))
    q["expanded"] = path["stats"].get("expanded", 0)
    q["sole_stop"] = path["stats"].get("sole_stop", 0)
    q["depth_limit"] = int(len(path["modal"]) >= 12)
    q["jumps"] = len(ordinary(path)) - 1
    cumul = [True] * 3
    for hop, (
        src,
        t,
        before,
        hits,
        moving,
        borrowed,
        advance,
        ev,
        actual,
        errors,
        toward,
        match,
        sign_ok,
    ) in enumerate(events, 1):
        kind = (
            "restored"
            if src in restored
            else "new"
            if src in inserted
            else "inherited"
            if borrowed
            else "direct"
        )
        assert kind == "direct" or borrowed
        if kind == "restored":
            q["tested_restored"] += 1
            q["restored_move"] += int(ev == 0)
            q["restored_valid"] += int(ev == 0 and hits[0] and cumul[0])
        assert hits[0] <= hits[1] <= hits[2]
        for key in (
            "all",
            "coarse" if coarse else "fine",
            kind if coarse else "fine_direct",
            f"level{level}",
            "hop1" if not before else "later",
            ("coarse_" if coarse else "fine_") + str(hop),
            *(("borrowed_" + str(hop),) if coarse and borrowed else ()),
        ):
            c = costs[arm, key]
            c["attempts"] += 1
            c["axis_error"] += errors[0]
            c["xyz_error"] += errors[1]
            c["xyz_radius"] += int(errors[1] <= e.radius and match)
            c["forward_count"] += int(toward)
            c["forward_hit"] += int(toward and hits[2])
            c["sign_hit"] += int(moving and sign_ok)
            c["moving"] += int(moving)
            c["moving_hit"] += int(moving and hits[2])
            for name, h in zip(AXES, hits, strict=True):
                c[name] += int(h)
        for k, name in enumerate(AXES):
            cumul[k] = cumul[k] and hits[k]
            if cumul[k]:
                q[name + "_span"] = t
                if ev != -1:
                    q[name + "_reach"] = max(q[name + "_reach"], advance)
    assert q["state_span"] <= q["xyz_span"] <= q["axis_span"] <= e.limit
    q["predicted"] = positions(e, frame, path)
    return q


def trajectory(e, frame, f, cache, costs, levels):
    arm = f["arm"]
    result = Counter()
    best = Counter()
    for parts in f["initial"]:
        for j, path in enumerate(parts):
            key = (
                tuple(map(tuple, path["exp"])),
                tuple(
                    (tuple(y) if y is not None else None, ev, tuple(a), b)
                    for y, ev, w, a, b in path["modal"]
                ),
            )
            if key not in cache:
                cache[key] = list(simulate(e, frame, path))
            q = tally(e, frame, path, cache[key], costs, arm, j)
            if j:
                pts = compress(map_word(ordinary(parts[0]), path["exp"]))
                expected = [y for _, y in pts]
                actual = ordinary(path)[1:]
                continued = bool(
                    expected
                    and len(actual) > len(expected)
                    and actual[: len(expected)] == expected
                )
                q["has_exit"] = int(bool(expected))
                q["matched_exits"] = int(bool(expected and actual[: len(expected)] == expected))
                q["continued"] = int(continued)
                q["beyond"] = len(actual) - len(expected) if continued else 0
                q["inferred_beyond"] = (
                    sum(bool(a[-1]) for a in path["modal"][len(expected) : len(actual)])
                    if continued
                    else 0
                )
                for field in (
                    "restored",
                    "inserted",
                    "tested_restored",
                    "restored_move",
                    "restored_valid",
                    "continued",
                    "beyond",
                    "inferred_beyond",
                    "at_cap",
                    "blocked",
                    "chains",
                ):
                    result[field] += q[field]
            levels[arm, j].update(q)
            for name in (
                *[k + "_span" for k in AXES],
                *[k + "_reach" for k in AXES],
                "predicted",
            ):
                for part in ("best", "upper" if j else "lower"):
                    key = part + "_" + name
                    best[key] = max(best[key], q[name])
    for name in AXES:
        key = name + "_reach"
        best[name + "_excess"] = max(0.0, best["upper_" + key] - best["lower_" + key])
        best[name + "_beyond_centers"] = max(
            0.0, best["upper_" + key] - best["lower_predicted"]
        )
    result.update(best)
    return result
