"""R180 同种子配对评估，重放所有含扰动控制，并独立计算预测前缀。"""

import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.spatial.distance import pdist

from benchmarks.arrival_audit import sign_test
from benchmarks.flight_trials import verify_csv
from benchmarks.horizon_audit import interval
from benchmarks.hover180_paths import horizon
from experiments.hover180 import ARCHIVE, CAP, CFG, TEST, TRAIN, Hover, read, snapshot
from namp.coordinates import FineFrame
from namp.training import _digest, _save, _summary
from namp.trajectory import stage

ARMS = ("fine", "a", "b", "cem", "zero")


def execute(e, t):
    assert not e.event(e.s) and e.steps < e.limit and np.max(np.abs(t["action"])) <= 1 + 1e-10
    e.step(t["action"])
    assert (
        np.allclose(t["state"], e.s, atol=1e-12, rtol=0) and abs(stage(e) - t["reward"]) < 1e-12
    )


def training(out):
    sources = {}
    for arm, seeds in TRAIN.items():
        start = read(ARCHIVE / arm / "initial.json.gz")
        end = read(snapshot(arm))
        tr = read(ARCHIVE / arm / "train.json.gz")
        assert tr["config"] == asdict(CFG)
        assert _digest(start) == tr["start"] and _digest(end) == tr["end"]
        prev = _summary(start)
        if "fine" in sources:
            assert sources["fine"] == tr["start"]
        sources["fine"] = tr["start"]
        for c, r in zip(seeds, tr["episodes"], strict=True):
            assert prev == r["training"]["before"] and r["training"]["loaded"]
            prev = r["training"]["after"]
            (w,) = r["windows"]
            e = Hover(c)
            for t in w["steps"]:
                execute(e, t)
            assert e.steps == r["steps"] and e.event(e.s) == r["event"]
            out["training"].append(
                dict(
                    arm=arm,
                    case=c,
                    steps=e.steps,
                    calls=r["calls"],
                    pairs=len(w["pairs"]),
                    nonzero=sum(p["gap"] != 0 for p in w["pairs"]),
                    updates=len(w["updates"]),
                    visits=prev["visits"],
                    contexts=prev["contexts"],
                    weights=prev["c_sha256"],
                )
            )
        assert prev == _summary(end)
        sources[arm] = tr["end"]
    return sources


def inspect(out, c, arm, r, sources):
    e = Hover(c)
    assert r["case"] == c and r["arm"] == arm.rstrip("8")
    cap = 2 * CAP if arm.endswith("8") else CAP
    if "source" in r:
        assert r["source"] == sources[r["arm"]]
        frame = FineFrame(r["h"], r["origin"])
    abort = r.get("abort")
    records = r["steps"] + ([abort] if abort else [])
    for t, step in enumerate(records, 1):
        assert 0 <= step["calls"] <= cap
        if step is abort:
            assert step["calls"] == cap and not e.event(e.s)
            break
        if "graphs" in step:
            ctr = step["counters"]
            trees = step["graphs"]
            assert 3 <= len(trees) == ctr["complete_iterations"] <= 4
            assert ctr["prior_calls"] == sum(len(it) - 1 for it in trees)
            assert step["calls"] == ctr["oracle_samples"] + (
                0 if t > 1 else CFG.warmup + len(e.actions)
            )
            assert sum(step["work"][::2]) >= sum(len(g["rows"]) for it in trees for g in it)
            if not arm.endswith("8"):
                for j, (it, path) in enumerate(zip(trees, step["paths"], strict=True), 1):
                    assert path == [g["exp"] for g in it[1:]]
                    if arm == "fine":
                        assert len(it) == 1
                    else:
                        assert len(it) == CFG.max_scales or min(it[-1]["exp"]) == CFG.max_exp
                    dist = pdist(it[0]["points"], "chebyshev")
                    for level, g in enumerate(it):
                        v = horizon(e, frame, it[: level + 1], step["action"])
                        out["levels"].append(
                            dict(
                                case=c,
                                arm=arm,
                                t=t,
                                it=j,
                                level=level,
                                top=int(level == len(it) - 1),
                                close=int(sum(dist < 2**CFG.max_exp)),
                                pairs=len(dist),
                                **v,
                            )
                        )
        execute(e, step)
    assert abort or e.event(e.s) or e.steps == e.limit
    first = records[0]
    assert first is not abort

    def hits(k):
        return sum(x["counters"][k] for x in r["steps"]) if "source" in r else None

    def nodes(x):
        return sum(x["work"][::2])

    def edges(x):
        return sum(x["work"][1::2])

    row = dict(
        case=c,
        arm=arm,
        cap=cap,
        ok=int(e.steps == e.limit and not e.event(e.s)),
        exit=int(bool(e.event(e.s))),
        abort=int(bool(abort)),
        steps=e.steps,
        attempts=len(records),
        calls=sum(s["calls"] for s in records),
        peak=max(s["calls"] for s in records),
        cpu=sum(s["cpu"] for s in records),
        wall=sum(s["wall"] for s in records),
        first_calls=first["calls"],
        first_cpu=first["cpu"],
        first_wall=first["wall"],
        nodes=nodes(first) if "source" in r else None,
        edges=edges(first) if "source" in r else None,
        fine_nodes=first.get("work", [None])[0],
        coarse_nodes=first.get("work", [0, 0, None])[2],
        total_nodes=sum(map(nodes, records)) if "source" in r else None,
        total_edges=sum(map(edges, records)) if "source" in r else None,
        priors=hits("prior_calls"),
        restored=hits("restored_puct_context_hits"),
        proposals=hits("continuous_proposals"),
    )
    out["episodes"].append(row)
    return row


def summarize(out):
    rows = out["episodes"]
    roots = defaultdict(list)
    for v in out["levels"]:
        if v["t"] == 1 and v["top"]:
            roots[v["case"], v["arm"]].append(v)
    for arm in (*ARMS, "a8", "fine8"):
        data = [r for r in rows if r["arm"] == arm]
        attempts = sum(r["attempts"] for r in data)
        summary = dict(
            arm=arm,
            n=len(data),
            first16=sum(r["ok"] for r in data[:16]),
            last16=sum(r["ok"] for r in data[16:]),
            **{k: sum(r[k] for r in data) for k in ("ok", "exit", "abort", "attempts")},
            **{
                k: mean(r[k] for r in data) if data[0][k] is not None else None
                for k in (
                    "first_calls",
                    "first_cpu",
                    "first_wall",
                    "nodes",
                    "edges",
                    "fine_nodes",
                    "coarse_nodes",
                )
            },
            **{
                k: sum(r[k] for r in data) / attempts if data[0][k] is not None else None
                for k in ("calls", "cpu", "wall", "total_nodes", "total_edges")
            },
        )
        out["summary"].append(summary)
        print(summary)
    for k in (
        "nodes",
        "strict",
        "ok",
        "raw",
        "direct",
        "executed",
        "near",
        "loose",
        "first_calls",
        "edges",
        "first_cpu",
        "extra",
        "merged",
        "fine",
        "expanded",
        "same",
    ):
        pairs = []
        for c in TEST:

            def metric(arm):
                if k in rows[0]:
                    return next(r[k] for r in rows if r["arm"] == arm and r["case"] == c)
                return mean(v[k] for v in roots[c, arm])

            a, b, f = map(metric, ("a", "b", "fine"))
            pairs.append(dict(case=c, full=(a + b) / 2, fine=f, d=(a + b) / 2 - f))
        val, lo, hi = interval(pairs, lambda r: r["d"], TEST)
        _, lower, upper = interval(pairs, lambda r: r["d"], TEST, alpha=0.05 / 3)
        primary = k in ("nodes", "strict", "ok")
        out["paired"].append(
            dict(
                metric=k,
                full=mean(r["full"] for r in pairs),
                fine=mean(r["fine"] for r in pairs),
                delta=val,
                low=lo,
                high=hi,
                sim_low=lower if primary else None,
                sim_high=upper if primary else None,
                p=sign_test([int(2 * r["d"]) for r in pairs]) if k == "ok" else None,
            )
        )


def sensitivity(out):
    """限额只拦截查询。完整冻结轨迹首次超过限额即按失败处理。"""
    rows = out["episodes"]
    wide = {a: {r["case"]: r for r in rows if r["arm"] == a} for a in ("a8", "fine8", "cem")}
    assert not any(r["abort"] for group in wide.values() for r in group.values())
    for limit in [2000, 2500, 3000, 3500, 4000, 4200, 4400, 4600, 4800, 5000, 8000]:
        ok = {}
        for a, by in wide.items():
            ok[a] = {c: int(r["peak"] <= limit and r["ok"]) for c, r in by.items()}
            if limit == CAP and a != "cem":
                assert ok[a] == {r["case"]: r["ok"] for r in rows if r["arm"] == a[:-1]}
        deltas = [dict(case=c, d=ok["a8"][c] - ok["fine8"][c]) for c in TEST]
        diff, lo, hi = interval(deltas, lambda r: r["d"], TEST)
        out["sensitivity"].append(
            dict(
                cap=limit,
                full=sum(ok["a8"].values()),
                fine=sum(ok["fine8"].values()),
                cem=sum(ok["cem"].values()),
                full_cut=sum(r["peak"] > limit for r in wide["a8"].values()),
                fine_cut=sum(r["peak"] > limit for r in wide["fine8"].values()),
                wins=sum(r["d"] > 0 for r in deltas),
                losses=sum(r["d"] < 0 for r in deltas),
                delta=diff,
                lo=lo,
                hi=hi,
                p=sign_test([r["d"] for r in deltas]),
            )
        )


def main(raw):
    out = defaultdict(list)
    sources = training(out)
    for c in TEST:
        path = ARCHIVE / f"{c}.json.gz"
        if raw:
            bundle = {a: read(raw / f"{c}_{a}.json.gz") for a in ARMS}
            for a in ("a", "fine"):
                if bundle[a]["abort"]:
                    bundle[a + "8"] = read(raw / f"{c}_{a}8.json.gz")
            _save(path, bundle)
        else:
            bundle = read(path)
        out["spread"].extend(bundle["zero"]["spread"])
        for arm in ARMS:
            inspect(out, c, arm, bundle[arm], sources)
        for arm in ("a", "fine"):
            orig = bundle[arm]
            ext = orig
            if orig["abort"]:
                suffix = bundle[arm + "8"]
                for k in ("h", "origin", "source"):
                    assert orig[k] == suffix[k]
                ext = {**suffix, "steps": orig["steps"] + suffix["steps"]}
                assert (suffix["steps"] or [suffix["abort"]])[0]["calls"] > CAP
            inspect(out, c, arm + "8", ext, sources)

        def actions(a):
            return [r["action"] for r in bundle[a]["steps"]]

        out["match"].append(
            dict(
                case=c,
                streams=int(actions("a") == actions("b")),
                first=int(actions("a")[0] == actions("fine")[0]),
                first_paths=int(
                    bundle["a"]["steps"][0]["paths"] == bundle["b"]["steps"][0]["paths"]
                ),
            )
        )
    summarize(out)
    sensitivity(out)
    for k, records in out.items():
        verify_csv(ARCHIVE, k, records, bool(raw))
    print("verified", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    main(parser.parse_args().raw)
