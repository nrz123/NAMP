"""Recompute R185 matches, independent trajectory replays and CPU contrasts."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from benchmarks.flight_trials import verify_csv
from benchmarks.hover181 import holm
from benchmarks.hover182_verify import crosscheck
from benchmarks.hover184 import config
from benchmarks.hover184_stats import contrast, describe
from benchmarks.hover184_verify import check_meta, inspect, replay
from experiments.hover180 import read
from experiments.hover185 import CASES, ENGINES, LIMITS, MODES, ROOT
from namp.training import _save


def stage(folder, case, engines=ENGINES):
    return {m: {a: read(folder / f"{case}_{m}_{a}.json.gz") for a in engines} for m in MODES}


def compare(case, mode, a, b, results):
    x, y = (results[k] for k in (a, b))
    same = ident = n = calls = 0
    before = after = 0.0
    for r, s in zip(x["records"], y["records"]):
        if r["stop"] or s["stop"]:
            break
        n += 1
        before += r["cpu"]
        after += s["cpu"]
        ident += r["decision"] == s["decision"]
        calls += r["calls"] == s["calls"]
        if r["action"] != s["action"]:
            break
        assert r["state"] == s["state"]
        same += 1
    return dict(
        case=case,
        mode=mode,
        reference=a,
        arm=b,
        common=n,
        equal_actions=same,
        equal_decisions=ident,
        equal_calls=calls,
        first_difference=same + 1 if same < n else None,
        ref_cpu=before,
        arm_cpu=after,
    )


def verify(out, case, data, meta, engines=ENGINES):
    ref = data["audit"][engines[0]]
    assert set(data) == set(MODES)
    for m in MODES:
        assert set(data[m]) == set(engines)
        for engine, z in data[m].items():
            check_meta(z, ref, case, "on_all" if m == "full" else "off_root", meta["sources"])
            assert z["engine"] == engine
    for engine in engines:
        audit = data["audit"][engine]
        bucket = defaultdict(list)
        diag = inspect(bucket, audit)
        inspect(bucket, data["full"][engine])
        for r in bucket["audit"]:
            out["audit"].append(dict(engine=engine, **r))
        for mode in LIMITS:
            result = replay(out, data[mode][engine], mode, audit, diag)
            result["arm"] = engine
        crosscheck(data["main"][engine], data["long"][engine])
    for a, b in combinations(engines, 2):
        for mode in LIMITS:
            out["prefixes"].append(compare(case, mode, a, b, data[mode]))
        for mode in ("audit", "full"):
            x, y = (data[mode][k] for k in (a, b))
            left, right = [{tuple(u): v for u, v in z["candidates"]} for z in (x, y)]
            diff = [abs(left[u] - right[u]) for u in left.keys() & right.keys()]
            done = x["stop"] is None and y["stop"] is None
            out["comparison"].append(
                dict(
                    case=case,
                    mode=mode,
                    reference=a,
                    arm=b,
                    complete=int(done),
                    action=int(x["action"] == y["action"]) if done else None,
                    decision=int(x["details"]["decision"] == y["details"]["decision"])
                    if done
                    else None,
                    graphs=int(x["graphs"] == y["graphs"]) if done else None,
                    candidates=int(left.keys() == right.keys()) if done else None,
                    compared=len(diff),
                    max_delta=max(diff, default=None),
                )
            )


def summarize(out, cases, engines=ENGINES):
    index = {(r["mode"], r["case"], r["arm"]): r.copy() for r in out["episodes"]}
    assert len(index) == len(cases) * len(engines) * len(LIMITS)
    for mode in LIMITS:
        common = [c for c in cases if all(index[mode, c, e]["delivered"] for e in engines)]
        for engine in engines:
            for panel, seeds in (("all", cases), ("common", common)):
                if seeds:
                    rows = [index[mode, c, engine] for c in seeds]
                    out["summary"].append(describe(rows, mode, engine, panel))
        for a, b in combinations(engines, 2):
            for metric in ("ok", "strict", "timeout"):
                contrast(out, mode, a, b, metric, index, cases, "all")
            if common:
                contrast(out, mode, a, b, "first_cpu", index, common, "common")
            pref = [
                r
                for r in out["prefixes"]
                if r["mode"] == mode and r["reference"] == a and r["arm"] == b and r["common"]
            ]
            if pref:
                for r in pref:
                    for side, engine in (("ref_cpu", a), ("arm_cpu", b)):
                        index[mode, r["case"], engine]["prefix_cpu"] = r[side] / r["common"]
                contrast(
                    out, mode, a, b, "prefix_cpu", index, [r["case"] for r in pref], "prefix"
                )
    for metric in ("ok", "strict", "first_cpu", "prefix_cpu", "timeout"):
        family = [r for r in out["paired"] if r["metric"] == metric]
        for r, p in zip(family, holm([r["p"] for r in family]), strict=True):
            r["holm"] = p


def main(raw):
    out = defaultdict(list)
    meta = config()
    meta["variants"] = {k: meta["variants"][k] for k in ("off_root", "on_all")}
    meta["engines"] = list(ENGINES)
    if raw:
        ROOT.mkdir(exist_ok=True)
    for c in CASES:
        path = ROOT / f"{c}.json.gz"
        if raw:
            data = stage(raw, c)
        else:
            rec = read(path)
            assert rec["meta"] == meta
            data = rec["data"]
        verify(out, c, data, meta)
        if raw:
            _save(path, dict(meta=meta, data=data))
    summarize(out, CASES)
    for name, rows in out.items():
        verify_csv(ROOT, name, rows, bool(raw))
    print("verified", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    main(parser.parse_args().raw)
