"""Audit locked selected rows and distinguish a projected law from a physical call."""

from collections import Counter

import numpy as np

from benchmarks.hover180_paths import horizon
from benchmarks.hover184_verify import realized
from experiments.hover180 import CFG, Hover
from namp.coordinates import FineFrame, project


def locked_rows(g):
    """Trace existing selected rows without the additional center-anchor test."""
    lookup = {tuple(p): i for i, p in enumerate(g["points"])}
    i = g["root"]
    seen = set()
    rows = []
    while i is not None and i not in seen and len(rows) < CFG.depth:
        seen.add(i)
        edges = g["locked"][i]
        rows.append([i, len(rows) + 1, edges])
        ((dest, code, w),) = edges
        assert w == 1
        i = lookup.get(tuple(dest)) if dest is not None and not code else None
    return rows


def cause(e, frame, g):
    """The most specific stopping event visible on the actual selected chain."""
    if not g["rows"]:
        center = frame.physical(
            [v * 2**x for v, x in zip(g["points"][g["root"]], g["exp"], strict=True)]
        )
        assert e.event(e.s) == 0 and e.region_anchor(center) == -1
        return "root_anchor"
    i, _, edges = g["rows"][-1]
    ((dest, code, w),) = edges
    assert w == 1
    if code == 2:
        return "dead"
    if code == -1:
        return "grid_failure" if "locked" in g and g["locked"][i][0][1] == 0 else "failure"
    assert code == 0 and dest is not None
    return "repeat" if dest in g["points"] else "outside"


def ancestry(levels):
    """Reconstruct exact fine source IDs of selected and propagated coarse rows."""
    g = levels[-1]
    if len(levels) == 1:
        return {}
    used = [{i for i, _, _ in level["rows"]} for level in levels]
    stats = Counter()
    for i, _, edges in g["rows"]:
        j = i
        for depth in reversed(range(1, len(levels))):
            upper, lower = levels[depth], levels[depth - 1]
            j = upper["src"][j]
            assert j is not None
            assert (
                list(project(lower["points"][j], lower["exp"], upper["exp"]))
                == upper["points"][i]
            )
            i = j
        stats["backed"] += 1
        stats["on_fine"] += int(j in used[0])
    if "locked" in g:
        lower = levels[-2]
        for i, j in enumerate(g["src"]):
            assert j is not None
            ((t, code, m),) = lower["locked"][j]
            ((u, k, w),) = g["locked"][i]
            assert m == w == 1
            if t is None:
                assert u is None and k == code
            else:
                mapped = list(project(t, lower["exp"], g["exp"]))
                if mapped == g["points"][i] and not code:
                    assert u is None and k == 2
                else:
                    assert mapped == u and k == code
            stats["checked"] += 1
    return stats


def audit(c, arm, z, flight, totals):
    e = Hover(c)
    first = flight["records"][0]
    assert z["arm"] == arm and z["digest"] == first["decision"]
    assert (
        z["action"] == first["action"]
        and z["calls"] == first["calls"]
        and z["work"] == first["work"]
    )
    for k in ("source", "used", "origin"):
        assert z[k] == flight[k]
    frame = FineFrame(z["used"], z["origin"])
    assert z["probes"][-1]["stages"][-1]["q"] == first["audit"]["q"]
    assert len(z["graphs"]) == len(first["paths"]) == len(z["probes"])
    for levels, probe, path in zip(z["graphs"], z["probes"], first["paths"], strict=True):
        assert [x["exp"] for x in levels[1:]] == path
        assert probe["start_calls"] == probe["end_calls"]
        assert probe["projected"] == sum(len(lo["points"]) for lo in levels[:-1])
        assert len(probe["stages"]) == len(levels) + 1
        if arm == "split":
            assert probe["stages"][0] == probe["stages"][-2]
        base = None
        for level, g in enumerate(levels):
            group = levels[: level + 1]
            v = horizon(e, frame, group, z["action"])
            assert 0 <= v["strict"] <= v["direct"] <= v["raw"] and v["extra"] == 0
            if not level:
                base = v["strict"]
            s = totals[arm, level]
            s.update(ancestry(group))
            reason = cause(e, frame, g)
            s[reason] += 1
            if reason == "root_anchor":
                s["root_loss"] += base
                center = frame.physical(
                    [x * (2**j) for x, j in zip(g["points"][g["root"]], g["exp"], strict=True)]
                )
                s["yaw"] += int(abs(center[5]) >= 1)
            s["loss"] += max(0, base - v["strict"])
            if "locked" in g:
                shadow = dict(g, rows=locked_rows(g))
                s["shadow"] += horizon(e, frame, [*levels[:level], shadow], z["action"])[
                    "strict"
                ]
            for k in ("points", "expanded", "raw", "strict", "executed", "same"):
                s[k] += v[k]
            s["realized"] += realized(e, frame, group, flight["records"])
            s["iterations"] += 1
    return dict(
        case=c,
        arm=arm,
        projected=sum(x["projected"] for x in z["probes"]),
        cache_hits=z["probes"][-1]["cached"],
        coarse_calls=sum(x["end_calls"] - x["start_calls"] for x in z["probes"]),
    )


def levels_table(totals):
    out = []
    for (arm, k), z in totals.items():
        n = z["iterations"]
        assert (
            sum(
                z[key]
                for key in (
                    "root_anchor",
                    "failure",
                    "grid_failure",
                    "repeat",
                    "dead",
                    "outside",
                )
            )
            == n
        )
        out.append(
            dict(
                arm=arm,
                level=k,
                iterations=n,
                **{
                    a: z[a] / n
                    for a in (
                        "points",
                        "expanded",
                        "raw",
                        "strict",
                        "executed",
                        "same",
                        "realized",
                    )
                },
                shadow=z["shadow"] / n if arm in ("full", "fixed") else None,
                **{
                    a: z[a]
                    for a in (
                        "root_anchor",
                        "yaw",
                        "root_loss",
                        "loss",
                        "grid_failure",
                        "failure",
                        "dead",
                        "repeat",
                        "outside",
                        "backed",
                        "on_fine",
                        "checked",
                    )
                },
            )
        )
    return out


def root_shifts(z):
    """Comparison on the identical fine graph before/after the coarse writes."""
    for k, probe in enumerate(z["probes"], 1):
        a, b = probe["stages"][0], probe["stages"][-2]
        x, y = np.array(a["q"]), np.array(b["q"])
        ma, mb = np.array(a["missing"]), np.array(b["missing"])
        yield dict(
            it=k,
            before=int(ma.sum()),
            after=int(mb.sum()),
            covered=int((ma > mb).sum()),
            new_hits=int(sum(r > a["revision"] for r in b["hit"])),
            changed=int((abs(x - y) > 1e-10).sum()),
            flip=int(x.argmax() != y.argmax()),
            writes=b["revision"] - a["revision"],
        )


def level_shifts(arm, z):
    """Only for the shared field. Compare consecutive writes on one fine graph."""
    for k, probe in enumerate(z["probes"], 1):
        steps = probe["stages"]
        for j, (a, b) in enumerate(zip(steps[:-1], steps[1:], strict=True)):
            x, y = np.asarray(a["q"]), np.asarray(b["q"])
            yield dict(
                arm=arm,
                it=k,
                level=len(steps) - 2 - j,
                writes=b["revision"] - a["revision"],
                hits=sum(r > a["revision"] for r in b["hit"]),
                covered=int(sum(a["missing"]) - sum(b["missing"])),
                changed=int((abs(x - y) > 1e-10).sum()),
                flip=int(x.argmax() != y.argmax()),
            )


def geometry(c, arm, z):
    """Three ways to locate a root; only the nested projection was used online."""
    from namp.coordinates import nearest_vertex

    e = Hover(c)
    frame = FineFrame(z["used"], z["origin"])
    for k, levels in enumerate(z["graphs"], 1):
        fine, coarse = levels[0], levels[-1]
        point = fine["points"][fine["root"]]
        assert tuple(point) == nearest_vertex(frame.local(e.s))
        size = 2 ** np.asarray(coarse["exp"])
        nested = tuple(coarse["points"][coarse["root"]])
        once = project(point, fine["exp"], coarse["exp"])
        exact = nearest_vertex(frame.local(e.s) / size)
        centers = [frame.physical(size * v) for v in (nested, once, exact)]
        events = [int(e.region_anchor(v) == -1) for v in centers]
        assert events[0] == int(not coarse["rows"])
        yield dict(
            case=c,
            arm=arm,
            it=k,
            nested=events[0],
            once=events[1],
            physical=events[2],
            different_cell=int(nested != exact),
            repeat_rounding=int(nested != once),
            rot_z=e.s[5],
            fine_index=point[5],
            size_z=size[5],
            nested_z=centers[0][5],
            once_z=centers[1][5],
            physical_z=centers[2][5],
        )
