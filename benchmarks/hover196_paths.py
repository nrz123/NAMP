"""Reproduce the first-decision predictions from immutable graphs, off policy."""

from collections import Counter
from statistics import mean

import numpy as np

from benchmarks.hover180_paths import command, key
from benchmarks.hover194_paths import check_trace
from experiments.hover180 import Hover
from namp.coordinates import FineFrame, nearest_vertex


def graph_rows(g, cap, nfine):
    rows = {}
    for (i, d, edges), parts, mass in zip(g["rows"], g["parts"], g["mass"], strict=True):
        x = tuple(g["points"][i])
        assert x not in rows and 1 <= d <= cap and 0 < mass <= 1 + 1e-10
        assert abs(sum(w for _, _, w in edges) - 1) < 1e-9
        assert all(w > 0 for _, _, w in edges)
        assert bool(parts) == (g["src"][i] is None)
        if parts:
            edge_mass = Counter()
            for j, src, weight in parts:
                assert 0 <= src < nfine and 0 <= j < len(edges) and weight > 0
                edge_mass[j] += weight
            assert all(abs(edge_mass[j] - v[2]) < 1e-9 for j, v in enumerate(edges))
        else:
            assert len(edges) == 1 and edges[0][2] == 1
        rows[x] = (d, i, edges, parts)
    return rows


def supports(truth, frame, levels, rows):
    """Continuous support for a fixed external reference, including its event codes."""
    point = tuple(levels[-1]["points"][levels[-1]["root"]])
    hits = 0
    for t, (s, code) in enumerate(truth, 1):
        if point not in rows or rows[point][0] != t:
            break
        rows_point = rows[point]
        point = key(frame, levels, s)
        if not any(dst and tuple(dst) == point and ev == code for dst, ev, _ in rows_point[2]):
            break
        hits = t
        if code:
            break
    return hits


def donor(parts, branch):
    """Largest contributor to the chosen outcome, stable ties. No future observations."""
    mass = Counter()
    for j, i, w in parts:
        if j == branch:
            mass[i] += w
    return max(mass, key=mass.get)


def physical_prefix(env, frame, fine):
    """Continuous, validated part of the unshortened fine path for this same pass."""
    s = env.s
    truth = []
    for i, t, edges in fine["rows"]:
        assert len(truth) + 1 == t and len(edges) == 1
        if tuple(fine["points"][i]) != nearest_vertex(frame.local(s)):
            break
        s = env.transition(s, fine["src"][i])
        y, ev, _ = edges[0]
        if not y or tuple(y) != nearest_vertex(frame.local(s)) or ev != env.event(s):
            break
        truth.append((s, ev))
        if ev:
            break
    return truth


def follow(env, frame, levels, rows, action, tag, errors):
    """Require an exact physical prefix to reach the first inferred transition.

    Then replay the modal path under its largest supporting donor commands.
    Keep measuring open-loop drift after a mismatch, but never extend the
    validated prefix across it. Each state starts at the real continuous root.
    """
    g = levels[-1]
    x = tuple(g["points"][g["root"]])
    s = env.s
    widths = np.array(frame.h) * (1 << np.array(g["exp"]))
    strict = verified = borrowed_at = aligned = 0
    correct_mass = 0.0
    for t in range(1, env.limit + 1):
        if x not in rows or rows[x][0] != t:
            break
        _, i, edges, parts = rows[x]
        j = max(range(len(edges)), key=lambda k: edges[k][2])
        y, code, prob = edges[j]
        if parts:
            if not borrowed_at:
                borrowed_at = t
                origin = np.asarray(s)
                start = np.array(x)
                for branch, src, fraction in parts:
                    y0, ev0, _ = edges[branch]
                    if y0 is not None:
                        s0 = env.transition(s, levels[0]["src"][src])
                        if tuple(y0) == key(frame, levels, s0) and ev0 == env.event(s0):
                            correct_mass += fraction
            u = levels[0]["src"][donor(parts, j)]
        else:
            src, u = command(levels, i)
            if not borrowed_at and src != nearest_vertex(frame.local(s)):
                break
        if t == 1:
            aligned = int(np.allclose(u, action, atol=1e-7, rtol=0))
        if not y:
            break
        after = np.array(env.transition(s, u))
        event = env.event(after)
        target = key(frame, levels, after)
        hit = tuple(y) == target and event == code
        if hit and verified == t - 1:
            verified = t
            if not borrowed_at:
                strict = t
        if borrowed_at:
            # Remove the initial quantization offset. Also report the error
            # in the current increment separately from cumulative drift.
            drift = (np.array(y) - start) * widths - (after - origin)
            local = (np.array(y) - x) * widths - (after - s)
            errors.append(
                dict(
                    **tag,
                    t=t,
                    k=t - borrowed_at + 1,
                    inferred=int(bool(parts)),
                    mass=prob,
                    event=event,
                    forecast=code,
                    match=int(hit),
                    supported=int(
                        any(v and tuple(v) == target and e == event for v, e, _ in edges)
                    ),
                    consecutive=int(verified == t),
                    position=float(np.linalg.norm(drift[:3])),
                    scaled=float(np.sqrt(np.mean((drift / env.scales) ** 2))),
                    local=float(np.sqrt(np.mean((local / env.scales) ** 2))),
                    grid=float(
                        np.sqrt(np.mean((((np.array(y) - target) * widths) / env.scales) ** 2))
                    ),
                )
            )
        if code or event or (not hit and not borrowed_at):
            break
        x, s = tuple(y), after
    assert 0 <= strict <= verified
    return strict, verified, aligned * verified, int(bool(borrowed_at)), correct_mass


def audit(z, trace, base, errors):
    check_trace(z, trace)
    env = Hover(z["case"])
    frame = FineFrame(trace["used"], trace["origin"])
    executed = [(r["state"], env.event(r["state"])) for r in z["records"] if not r["stop"]]
    result = []
    first = z["records"][0]
    for it, (graphs, ref, ns, path, lengths) in enumerate(
        zip(
            trace["graphs"],
            base["graphs"],
            first["nodes"],
            first["paths"],
            first["lengths"],
            strict=True,
        )
    ):
        assert [g["exp"] for g in graphs] == [[0] * 12, *path]
        assert [len(g["points"]) for g in graphs] == ns
        truth = physical_prefix(env, frame, ref[0])
        each = []
        for j, g in enumerate(graphs):
            assert len(g["src"]) == ns[j]
            if j:
                assert all(i is None or 0 <= i < ns[j - 1] for i in g["src"])
            levels = graphs[: j + 1]
            cap = z["core"]["depth"] if j else z["fine_depth"]
            rows = graph_rows(g, cap, ns[0])
            assert tuple(g["points"][g["root"]]) == key(frame, levels, env.s)
            raw = max((r[0] for r in rows.values()), default=0)
            if rows:
                assert raw == lengths[j]
            else:
                center = np.array(g["points"][g["root"]]) * (1 << np.array(g["exp"]))
                assert env.region_anchor(frame.physical(center)) == -1
            tag = dict(case=z["case"], arm=z["arm"], iteration=it, scale=j)
            strict, mode, aligned, reached, correct_mass = follow(
                env, frame, levels, rows, trace["action"], tag, errors
            )
            assert mode <= raw and (mode == strict or reached)
            each.append(
                dict(
                    raw=raw,
                    strict=strict,
                    mode=mode,
                    aligned=aligned,
                    reached=reached,
                    correct=correct_mass,
                    reference=supports(truth, frame, levels, rows),
                    windy=supports(executed, frame, levels, rows),
                    mixed=int(any(bool(r[3]) for r in rows.values())),
                )
            )
        v = {k: max(r[k] for r in each) for k in each[0]}
        v.update(
            trials=sum(r["reached"] for r in each),
            mass=sum(r["correct"] for r in each),
            fine=each[0]["strict"],
            coarse=max(r["raw"] for r in each[1:]),
            gain=v["mode"] - v["strict"],
            ref_length=len(truth),
            gain_rounds=int(v["mode"] > v["strict"]),
        )
        v.pop("correct")
        for k in ("raw", "strict", "mode", "reference", "windy"):
            v["beyond_" + k] = int(v[k] > z["fine_depth"] + 1)
        result.append(v)
    return {k: mean(r[k] for r in result) for k in result[0]}
