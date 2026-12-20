"""R166 从冻结链重放物理后继与安全后缀，按种子配对。"""

import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.horizon_audit import (
    ARCHIVE,
    ARMS,
    BATCHES,
    CAP,
    CFG,
    GROUPS,
    HIGH,
    NEW,
    OLD,
    PRIOR,
    SETTINGS,
    STEP,
    checkpoint,
    command,
    read,
    target,
)
from namp.coordinates import FineFrame
from namp.training import _digest, _save

from .flight_trials import verify_csv
from .horizon_paths import CODES, ENV, horizon, quantization, switching, tables
from .learning import exact
from .reliable_data import verify_main
from .return_trace import loss, optimal


def avg(rows, k):
    vals = [r[k] for r in rows if r[k] is not None]
    return mean(vals) if vals else None


def interval(rows, func, seeds, alpha=0.05):
    if not rows:
        return None, None, None
    totals = np.array(
        [
            [sum(func(r) for r in rows if r["case"] == s), sum(r["case"] == s for r in rows)]
            for s in seeds
        ]
    )
    rng = np.random.default_rng(166)
    draw = rng.integers(len(seeds), size=(10000, len(seeds)))
    num, den = totals[draw].sum(axis=1).T
    low, high = np.quantile(num[den > 0] / den[den > 0], [alpha / 2, 1 - alpha / 2])
    return totals[:, 0].sum() / len(rows), low, high


def measure(out, tag, state, data, ref):
    rec = data["record"]
    frame = FineFrame(data["h"], data["origin"])
    initial = tag["arm"] == "main"
    q = ref[state]
    cmd = command(rec["action"])
    j = CODES.index(cmd)
    early, late, safe = tables()
    assert [a for a, _ in rec["scores"]][:5] == ENV.actions.tolist()
    points = []
    for it, graphs in enumerate(rec["graphs"], 1):
        assert len(graphs) == 4
        views = [horizon(graphs[: tier + 1], frame, state) for tier in range(4)]
        fine = views[0]
        for level, v in enumerate(views):
            col = CODES.index(v["first"])
            v.update(
                level=level,
                exp="/".join(map(str, graphs[level]["exp"])),
                same=int(fine["first"] == v["first"]),
                earliest=early[state][col],
                latest=late[state][col],
                fine=fine["direct"],
                fine_raw=fine["raw"],
                fine_aligned=fine["aligned"],
            )
            if initial:
                out["levels"].append(dict(**tag, it=it, **v))
        if initial:
            for z in switching(graphs[0], frame, state):
                out["switches"].append(dict(**tag, it=it, **z))
        points.append(views)
    metrics = dict(
        cmd=cmd,
        loss=loss(q, j),
        hit=optimal(q, j),
        risk=1 - safe[state][j] / 5 ** (ENV.limit - state[2]),
        vx=state[0],
        vy=state[1],
        hx=data["h"][0],
        hy=data["h"][1],
        n=len(points),
        fine=mean(v[0]["direct"] for v in points),
        coarse=mean(v[3]["direct"] for v in points),
        raw_fine=mean(v[0]["raw"] for v in points),
        raw_coarse=mean(v[3]["raw"] for v in points),
    )
    for a, samples in zip(CODES, rec["samples"], strict=True):
        info = quantization(frame, state, a, samples)
        out["quant"].append(dict(**tag, cmd=a, hx=data["h"][0], hy=data["h"][1], **info))
    return metrics


def audit_case(out, g, c, data, source, ref):
    m = data["main"]
    split = "old" if c in OLD else "new"
    key = dict(split=split, stream=g, case=c)
    steps = m["steps"]
    assert (g, c, source) == (m["stream"], m["case"], data["source"])
    assert source == m["source"]
    env = type(ENV)(c)
    verify_main(env, steps, m)
    if c in OLD:
        assert _digest(m) == _digest(read(target(PRIOR, g, c))["main"])
    out["episodes"].append(
        dict(
            **key,
            steps=len(steps),
            arrived=int(len(steps) >= STEP),
            safe=int(not env.event(env.s)),
            calls=m["calls"],
            iterations=m["metrics"]["complete_iterations"],
            source=source,
            digest=_digest(data),
        )
    )
    if len(steps) < STEP:
        assert data["record"] is None
        return
    state = tuple(map(int, steps[STEP - 2]["state"]))
    tag = dict(**key, arm="main", cap=0)
    assert data["record"]["action"] == steps[STEP - 1]["action"]
    assert [[v["exp"] for v in gs[1:]] for gs in data["record"]["graphs"]] == steps[STEP - 1][
        "paths"
    ]
    out["main"].append(dict(**tag, **measure(out, tag, state, data, ref)))
    if c in OLD:
        return
    assert set(data["high"]) == {k for k, x in data["controls"].items() if x["hit"]}
    for cap in (CAP, HIGH):
        for arm in ARMS:
            tag = dict(**key, arm=arm, cap=cap)
            low = data["controls"][arm]
            b = data["high"].get(arm, low) if cap == HIGH else low
            assert b["ends"][: len(low["ends"])] == low["ends"]
            assert b["source"] == source and b["origin"] == data["origin"]
            assert np.array_equal(
                b["h"],
                np.array(data["h"]) * ([0.5, 0.5, 1] if arm == "precision" else [1, 1, 1]),
            )
            ends = b["ends"]
            assert bool(ends) == (b["record"] is not None)
            assert (
                (b["paid"] == cap and len(ends) < BATCHES) if b["hit"] else len(ends) == BATCHES
            )
            assert all(45 <= n <= b["paid"] <= cap and 3 <= it <= 7 for n, it, a in ends)
            assert [v[0] for v in ends] == sorted(v[0] for v in ends)
            metrics = dict(
                cmd=None,
                loss=None,
                hit=None,
                risk=None,
                vx=state[0],
                vy=state[1],
                hx=b["h"][0],
                hy=b["h"][1],
                n=None,
                fine=None,
                coarse=None,
                raw_fine=None,
                raw_coarse=None,
            )
            if ends:
                assert ends[-1][2] == b["record"]["action"]
                metrics = measure(out, tag, state, b, ref)
                assert metrics["n"] == ends[-1][1]
            out["budget"].append(
                dict(
                    **tag,
                    paid=b["paid"],
                    used=ends[-1][0] if ends else 0,
                    complete=int(bool(ends)),
                    batches=len(ends),
                    iterations=sum(x[1] for x in ends),
                    **metrics,
                )
            )


def summary(out):
    for split, seeds in [("old", OLD), ("new", NEW)]:

        def subset(key):
            return [r for r in out[key] if r["split"] == split]

        for tier in range(4):
            rows = [r for r in subset("levels") if r["level"] == tier]
            pair = [r for r in rows if r["same"]]
            delta, low, high = interval(pair, lambda r: r["direct"] - r["fine"], seeds)
            forced = [r for r in pair if r["latest"] is not None]
            out["horizons"].append(
                dict(
                    split=split,
                    level=tier,
                    n=len(rows),
                    same=len(pair),
                    **{
                        k: avg(pair, k)
                        for k in ("raw", "direct", "aligned", "optimistic", "fine", "fine_raw")
                    },
                    delta=delta,
                    low=low,
                    high=high,
                    longer=sum(r["direct"] > r["fine"] for r in pair),
                    shorter=sum(r["direct"] < r["fine"] for r in pair),
                    raw_longer=sum(r["raw"] > r["fine_raw"] for r in pair),
                    raw_only=sum(
                        r["raw"] > r["fine_raw"] and r["direct"] <= r["fine"] for r in pair
                    ),
                    **{
                        k: sum(r["reason"] == k for r in pair)
                        for k in ("unsupported", "interpolated", "outside", "terminal")
                    },
                    forced=len(forced),
                    reached=sum(r["direct"] >= r["latest"] for r in forced),
                )
            )
        sw = subset("switches")
        reachable = [r for r in sw if r["reachable"]]

        def total(k):
            return sum(r[k] for r in sw)

        den = total("arrival")
        out["safety"].append(
            dict(
                split=split,
                n=len(sw),
                reach=len(reachable),
                unique=len(set((r["state"], r["after"]) for r in reachable)),
                nominal=sum(r["new_safe"] for r in reachable),
                saved=sum(r["new_safe"] > r["old_safe"] for r in reachable),
                broken=sum(r["new_safe"] < r["old_safe"] for r in reachable),
                supported=sum(r["arrival"] > 0 for r in sw),
                weight=den,
                **{
                    k: total(k) / den
                    for k in ("safe_old", "safe_new", "certain", "possible", "gain", "harm")
                },
            )
        )
        for cap in [0] if split == "old" else [0, CAP, HIGH]:
            for arm in ["main"] if not cap else ARMS:
                rows = [r for r in subset("quant") if r["cap"] == cap and r["arm"] == arm]
                if not rows:
                    continue
                out["bias"].append(
                    dict(
                        split=split,
                        cap=cap,
                        arm=arm,
                        n=len(rows),
                        **{
                            k: avg(rows, k)
                            for k in (
                                "mismatch",
                                "grid_error",
                                "event_error",
                                "absorbed",
                                "sample_miss",
                                "tv",
                            )
                        },
                        **{
                            "abs_" + k: mean(abs(r[k]) for r in rows if r[k] is not None)
                            for k in ("dx", "dy")
                        },
                    )
                )
    for cap in (CAP, HIGH):
        groups = {
            a: [r for r in out["budget"] if r["arm"] == a and r["cap"] == cap] for a in ARMS
        }
        common = set.intersection(
            *[{(x["stream"], x["case"]) for x in rs if x["complete"]} for rs in groups.values()]
        )
        baseline = {(x["stream"], x["case"]): x for x in groups["base"]}
        for a, rs in groups.items():
            shared = [r for r in rs if (r["stream"], r["case"]) in common]

            def diff(r):
                return r["loss"] - baseline[r["stream"], r["case"]]["loss"]

            d, lo, hi = interval(shared, diff, NEW, 0.05 / 3)
            out["comparison"].append(
                dict(
                    cap=cap,
                    arm=a,
                    n=len(rs),
                    complete=sum(x["complete"] for x in rs),
                    paid=avg(rs, "paid"),
                    spent_at_cap=sum(r["paid"] == cap for r in rs),
                    used=avg(rs, "used"),
                    common=len(shared),
                    hits=sum(x["hit"] for x in shared),
                    delta=d,
                    low=lo,
                    high=hi,
                    changed=sum(
                        r["cmd"] != baseline[r["stream"], r["case"]]["cmd"] for r in shared
                    ),
                    **{
                        k: avg(shared, k)
                        for k in (
                            "loss",
                            "risk",
                            "fine",
                            "coarse",
                            "raw_fine",
                            "raw_coarse",
                            "iterations",
                        )
                    },
                )
            )


def audit(folder, pack):
    out = defaultdict(list)
    assert asdict(CFG) == read(SETTINGS / "config.json.gz")
    sources = {g: _digest(read(checkpoint(g))) for g in "ab"}
    ref = exact()
    folder.mkdir(exist_ok=True, parents=True)
    for start in range(0, len(GROUPS), 8):
        pairs = GROUPS[start : start + 8]
        path = folder / f"batch_{start // 8:02}.json.gz"
        records = [read(target(pack, g, c)) for g, c in pairs] if pack else read(path)
        for (g, c), data in zip(pairs, records, strict=True):
            audit_case(out, g, c, data, sources[g], ref)
        if pack:
            _save(path, records)
    summary(out)
    for k, data in out.items():
        rows = [
            {
                a: round(float(v), 12) if isinstance(v, (float, np.floating)) else v
                for a, v in r.items()
            }
            for r in data
        ]
        verify_csv(folder, k, rows, bool(pack))
        print(k, len(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    p.add_argument("--pack", type=Path)
    args = p.parse_args()
    audit(args.folder, args.pack)
