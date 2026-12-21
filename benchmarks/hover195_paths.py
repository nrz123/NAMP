"""Audit continuous nominal prefixes, independently of flight timing."""

from statistics import mean

import numpy as np

from benchmarks.hover180_paths import command, horizon
from benchmarks.hover194_paths import check_trace, stop
from experiments.hover180 import Hover
from experiments.hover195 import limits
from namp.coordinates import FineFrame


def same_prefix(levels, reference, n):
    def commands(gs):
        return [command(gs, i) for i, _, _ in gs[-1]["rows"][:n]]

    a, b = commands(levels), commands(reference)
    return len(a) == len(b) == n and a == b


def inspect_arm(z, t, base):
    check_trace(z, t)
    assert t["variant"] == z["variant"]
    p, q = limits(z["variant"], 0)
    frame = FineFrame(t["used"], t["origin"])
    env = Hover(z["case"])
    first = z["records"][0]
    rows = []
    for gs, ref, ns, ls, path in zip(
        t["graphs"],
        base["graphs"],
        first["nodes"],
        first["lengths"],
        first["paths"],
        strict=True,
    ):
        assert [g["exp"] for g in gs] == [[0] * 12, *path]
        assert [len(g["points"]) for g in gs] == ns
        stats = []
        for j, g in enumerate(gs):
            assert len(g["src"]) == ns[j]
            if j:
                assert all(0 <= idx < ns[j - 1] for idx in g["src"])
            else:
                assert all(len(a) == 4 for a in g["src"])
            sub = gs[: j + 1]
            cap = q if j else p
            cause = stop(g, cap)
            if cause == "root_anchor":
                k = np.asarray(g["points"][g["root"]]) * (1 << np.array(g["exp"]))
                assert env.region_anchor(frame.physical(k)) == -1
            else:
                assert len(g["rows"]) == ls[j]
            assert len({i for i, _, _ in g["rows"]}) == len(g["rows"]) <= min(ns[j], cap)
            for d, (i, h, e) in enumerate(g["rows"], 1):
                assert h == d and 0 <= i < ns[j] and len(e) == 1 and e[0][2] == 1
            v = horizon(env, frame, sub, t["action"])
            assert 0 <= v["executed"] <= v["strict"] <= v["raw"] == len(g["rows"])
            assert v["extra"] == 0 and v["raw"] <= p + 1
            v["extension"] = int(j > 0 and v["strict"] > p)
            v["same_base"] = int(v["extension"] and same_prefix(sub, ref[:1], p + 1))
            stats.append(v)
        fine, *coarse = stats
        rows.append(
            dict(
                fine=fine["strict"],
                coarse=max(v["strict"] for v in coarse),
                best=max(v["strict"] for v in stats),
                top_strict=stats[-1]["strict"],
                eligible=int(ns[0] == p + 1),
                raw_extra=int(any(v["raw"] > p for v in coarse)),
                extra=int(any(v["extension"] for v in coarse)),
                aligned=int(any(v["executed"] > p for v in coarse)),
                matched=int(any(v["same_base"] for v in coarse)),
            )
        )
    assert all(r["aligned"] <= r["extra"] <= r["raw_extra"] <= r["eligible"] for r in rows)
    return {
        **{k: mean(r[k] for r in rows) for k in ("fine", "coarse", "best", "top_strict")},
        **{
            k: sum(r[k] for r in rows)
            for k in ("eligible", "raw_extra", "extra", "aligned", "matched")
        },
        "any_extra": int(any(r["extra"] for r in rows)),
        "first_rounds": len(rows),
    }


def full_counts(z):
    reached = extended = overrun = layers = 0
    for step, r in enumerate(z["records"]):
        if r["stop"]:
            break
        p, q = limits(z["variant"], step)
        for ns, ls, ds in zip(r["nodes"], r["lengths"], r["depths"], strict=True):
            assert len(ns) == len(ls) == len(ds)
            assert all(
                d <= size <= min(n, p if not j else q)
                for j, (d, size, n) in enumerate(zip(ds, ls, ns, strict=True))
            )
            assert ns[0] <= p + 1 and max(ls) <= p + 1
            if ns[0] == p + 1:
                reached += 1
            if max(ls[1:]) > p:
                extended += 1
                overrun += int(p + 1 > Hover.limit - step)
                layers += sum(size > p for size in ls[1:])
    return dict(boundary=reached, longer=extended, out_of_time=overrun, extra_layers=layers)
