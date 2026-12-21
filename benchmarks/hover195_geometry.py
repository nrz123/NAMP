"""Offline integer projections of every realized base fine graph, with fixed chart."""

from collections import Counter

import numpy as np

from namp.coordinates import project

AXES = ("x", "y", "z", "rx", "ry", "rz", "vx", "vy", "vz", "wx", "wy", "wz")


def count_rows(x):
    return len(set(map(tuple, x.tolist())))


def reduce_points(x, delta):
    width = 1 << np.asarray(delta)
    return (x + width // 2) // width


def inspect_round(coords, path, nodes, frame, env, tally, axes):
    x = np.asarray(coords, dtype=np.int64)
    assert x.shape == (nodes[0], 12) and count_rows(x) == len(x)
    assert len(path) == 3 and len(nodes) == 4
    first = x
    before = np.zeros(12, dtype=int)
    for j, (step, n) in enumerate(zip(path, nodes[1:], strict=True), 1):
        after = np.asarray(step)
        x = reduce_points(x, after - before)
        assert count_rows(x) == n
        tally[f"level{j}"] += n
        before = after
    # Match the first decision's number of axes and stride, change only its axis.
    # This is a geometric oracle, never an input to control or a ranking of rewards.
    single = int(np.count_nonzero(path[0]) == 1)
    tally["single_trials"] += single
    best = nodes[1]
    if single:
        stride = max(path[0])
        assert stride in (1, 2)
        best = min(count_rows(reduce_points(first, v)) for v in np.eye(12, dtype=int) * stride)
    tally["single_fine"] += single * len(first)
    tally["single_chosen"] += single * nodes[1]
    tally["single_best"] += single * best
    tally["better_axis"] += int(single and best < nodes[1])
    tally["no_axis"] += int(single and best == nodes[0])
    chosen = before > 0
    keep = first[:, ~chosen]
    floor = count_rows(keep)
    # This is the lower bound on the number of cells if untouched axes are fixed.
    assert 1 <= floor <= nodes[-1]
    tally["rounds"] += 1
    tally["fine"] += len(first)
    tally["axes"] += int(chosen.sum())
    tally["only1"] += int(chosen.sum() == 1)
    tally["at_most2"] += int(chosen.sum() <= 2)
    tally["none_merged"] += int(nodes[0] == nodes[-1])
    tally["floor"] += floor
    tally["adjacent"] += len(first) - 1
    tally["blocked"] += int(np.any(keep[1:] != keep[:-1], axis=1).sum())
    tally["adjacent_merged"] += int(np.all(x[1:] == x[:-1], axis=1).sum())
    # Half-up rounding of integer coordinates, checked against the planner's projection.
    assert tuple(x[0]) == root_path(first[0].tolist(), path)

    def terminal(point, width):
        return int(env.region_anchor(frame.physical(point * width)) is not None)

    tally["root_anchor"] += terminal(x[0], 1 << before)
    direct = reduce_points(first, before)
    tally["same_final_direct"] += count_rows(direct)
    tally["changed_rounding"] += int(np.any(x != direct, axis=1).sum())
    all_axes = first
    for j in (1, 2, 3):
        all_axes = reduce_points(all_axes, 1)
        tally[f"uniform{j}"] += count_rows(all_axes)
        tally[f"uniform{j}_anchor"] += terminal(all_axes[0], 1 << j)
    for i, name in enumerate(AXES):
        z = axes[name]
        z["selected"] += int(chosen[i])
        z["constant_selected"] += int(chosen[i] and np.all(first[:, i] == first[0, i]))
        z["varies"] += int(np.any(first[:, i] != first[0, i]))
        z["unmerged_edges"] += int(np.count_nonzero(x[1:, i] != x[:-1, i]))
        z["untouched_edges"] += int(not chosen[i]) * int(
            np.count_nonzero(first[1:, i] != first[:-1, i])
        )


def root_path(point, path):
    prev = (0,) * 12
    for exp in path:
        point = project(point, prev, exp)
        prev = exp
    return point


def geometry(base, frame, env):
    t = Counter()
    axes = {k: Counter() for k in AXES}
    for r in base["records"]:
        if r["stop"]:
            break
        t["steps"] += 1
        t["lookups"] += r["metrics"]["prior_calls"]
        t["restored"] += r["metrics"]["restored_puct_context_hits"]
        for coords, path, ns in zip(r["coordinates"], r["paths"], r["nodes"], strict=True):
            inspect_round(coords, path, ns, frame, env, t, axes)
    return t, axes


def combine(name, cases, geos, out):
    all_t = Counter()
    all_a = {k: Counter() for k in AXES}
    for c in cases:
        t, axes = geos[c]
        all_t.update(t)
        for k in AXES:
            all_a[k].update(axes[k])
    t = all_t
    out["geometry"].append(
        dict(
            panel=name,
            **dict(t),
            mean_axes=t["axes"] / t["rounds"],
            reduction=1 - t["level3"] / t["fine"],
            ceiling=1 - t["floor"] / t["fine"],
            adjacent_blocked=t["blocked"] / t["adjacent"],
        )
    )
    for k in AXES:
        out["axes"].append(
            dict(
                panel=name, axis=k, rounds=t["rounds"], adjacent=t["adjacent"], **dict(all_a[k])
            )
        )
