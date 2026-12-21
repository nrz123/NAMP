"""Re-execute all delivered flight commands, verify graph fingerprints, and compute paired outcomes."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from benchmarks.flight_trials import verify_csv
from benchmarks.hover180 import execute
from benchmarks.hover181 import holm
from benchmarks.hover182_stats import interval, signed_p
from benchmarks.hover182_verify import check_frame, check_path
from experiments.hover180 import CAP, CFG, Hover, read, snapshot
from experiments.hover181 import stream
from experiments.hover183 import AUDIT, CASES, COUNTS, LIMITS, METHODS, ROOT
from namp.training import _digest, _encode, _save

ENDS = ("ok", "exit", "calls", "cpu")
FIELDS = ("action", "state", "reward", "calls", "paths", "passes", "verification", "candidates")


def check_run(z, c, method, mode, ref, sources):
    check_frame(z, ref, c, "auto", sources)
    assert (z["method"], z["mode"], z["limit"]) == (method, mode, LIMITS.get(mode))
    e = Hover(c)
    records = z["records"]
    assert 1 <= len(records) <= e.limit and records[0]["cpu"] >= z["init"] >= 0
    totals = Counter()
    for i, r in enumerate(records):
        assert 0 <= r["calls"] <= CAP and r["cpu"] >= 0 and r["wall"] >= 0
        assert len(r["work"]) == 4 and min(r["work"]) >= 0
        if r["stop"]:
            assert i == len(records) - 1 and "action" not in r and not e.event(e.s)
            if r["stop"] == "cpu":
                assert mode in LIMITS
            else:
                assert r["stop"] == "calls" and r["calls"] == CAP
            break
        assert mode == "audit" or r["cpu"] <= LIMITS[mode]
        check_path(r["paths"], "auto")
        m = r["metrics"]
        assert m["complete_iterations"] == len(r["paths"])
        assert m["prior_calls"] == sum(map(len, r["paths"]))
        assert m["oracle_samples"] + (0 if i else CFG.warmup + len(e.actions)) == r["calls"]
        assert m["chain_expanded_nodes"] <= sum(r["work"][::2])
        assert r["action"] in [a for a, _ in r["candidates"]]
        assert set(r["savings"]) == set(COUNTS) and min(r["savings"].values()) >= 0
        if method == "original":
            assert not any(r["savings"].values())
        totals.update(m)
        execute(e, r)
    end = records[-1]["stop"]
    assert end or e.steps == e.limit or e.event(e.s)
    return dict(
        case=c,
        mode=mode,
        method=method,
        stream=stream(c),
        outcome=end or ("exit" if e.event(e.s) else "ok"),
        steps=e.steps,
        attempts=len(records),
        first=int(not records[0]["stop"]),
        first_cpu=records[0]["cpu"],
        cpu=sum(r["cpu"] for r in records),
        wall=sum(r["wall"] for r in records),
        calls=sum(r["calls"] for r in records),
        peak=max(r["calls"] for r in records),
        priors=totals["prior_calls"],
        restored=totals["restored_puct_context_hits"],
    )


def common(left, right):
    for x, y in zip(left["records"], right["records"]):
        if x["stop"] or y["stop"]:
            break
        yield x, y


def match(pair):
    x, y = pair
    for k in FIELDS:
        assert _encode(x[k]) == _encode(y[k]), k
    mx, my = x["metrics"], y["metrics"]
    for k in set(mx) - {"chain_expanded_nodes"}:
        assert mx[k] == my[k], k
    delta = sum(x["work"][::2]) - sum(y["work"][::2])
    assert delta == y["savings"]["prefix_nodes_reused"]
    assert delta == mx["chain_expanded_nodes"] - my["chain_expanded_nodes"]


def verify(out, mode, c, bundle, ref, sources):
    assert set(bundle) == set(METHODS)
    rows = [check_run(bundle[a], c, a, mode, ref, sources) for a in METHODS]
    out["episodes"].extend(rows)
    a, b = [bundle[k] for k in METHODS]
    if mode == "audit":
        assert a["counts"] == b["counts"] and a["hashes"] == b["hashes"]
        assert a["indexed"] == a["counts"]["rows"] >= b["indexed"]
        assert rows[0]["outcome"] == rows[1]["outcome"] and rows[0]["steps"] == rows[1]["steps"]
        out["audit"].append(
            dict(
                case=c,
                **a["counts"],
                old_index=a["indexed"],
                new_index=b["indexed"],
                **{"hash_" + k: v for k, v in a["hashes"].items()},
            )
        )
    pairs = list(common(a, b))
    for pair in pairs:
        match(pair)
    if all(r["outcome"] != "cpu" for r in rows):
        assert rows[0]["outcome"] == rows[1]["outcome"] and rows[0]["steps"] == rows[1]["steps"]
    end0, end1 = [r["outcome"] for r in rows]
    entry = dict(
        case=c,
        mode=mode,
        original=end0,
        incremental=end1,
        shared=len(pairs),
        candidates=sum(len(x["candidates"]) for x, y in pairs),
        max_q_error=max(
            (
                abs(u - v)
                for x, y in pairs
                for (_, u), (_, v) in zip(x["candidates"], y["candidates"], strict=True)
            ),
            default=None,
        ),
        common_calls=sum(x["calls"] for x, y in pairs),
        iterations=sum(x["metrics"]["complete_iterations"] for x, y in pairs),
        additions=sum(x["metrics"]["coarse_frontier_added"] for x, y in pairs),
        interpolation=sum(x["metrics"]["interpolated_points_built"] for x, y in pairs),
        **{k: sum(y["savings"][k] for x, y in pairs) for k in COUNTS},
    )
    for j, key in enumerate(("old", "new")):
        rr = [pair[j] for pair in pairs]
        entry[key + "_cpu"] = sum(r["cpu"] for r in rr)
        entry[key + "_wall"] = sum(r["wall"] for r in rr)
        entry[key + "_nodes"] = sum(sum(r["work"][::2]) for r in rr)
        entry[key + "_coarse"] = sum(r["work"][2] for r in rr)
        entry[key + "_edges"] = sum(sum(r["work"][1::2]) for r in rr)
    out["pairs"].append(entry)


def describe(out):
    for mode in [*LIMITS, "audit"]:
        pairs = [r for r in out["pairs"] if r["mode"] == mode]
        for method, tag in zip(METHODS, ("old", "new"), strict=True):
            rows = [r for r in out["episodes"] if r["mode"] == mode and r["method"] == method]
            ends = Counter(r["outcome"] for r in rows)
            n = sum(p["shared"] for p in pairs)
            out["summary"].append(
                dict(
                    mode=mode,
                    method=method,
                    n=len(rows),
                    **{k: ends[k] for k in ENDS},
                    delivered=sum(r["first"] for r in rows),
                    first_attempt_cpu=mean(r["first_cpu"] for r in rows)
                    if mode in LIMITS
                    else None,
                    executed=sum(r["steps"] for r in rows),
                    attempts=sum(r["attempts"] for r in rows),
                    priors=sum(r["priors"] for r in rows),
                    restored=sum(r["restored"] for r in rows),
                    shared=n,
                    candidates=sum(p["candidates"] for p in pairs),
                    max_q_error=max(p["max_q_error"] for p in pairs if p["shared"]),
                    calls_per_shared=sum(p["common_calls"] for p in pairs) / n,
                    **{
                        "shared_" + k: sum(p[tag + "_" + k] for p in pairs) / n
                        if mode != "audit" or k not in ("cpu", "wall")
                        else None
                        for k in ("cpu", "wall", "nodes", "coarse", "edges")
                    },
                )
            )
        if mode not in LIMITS:
            continue

        def stat(metric, subset, left, right):
            d = [y - x for x, y in zip(left, right, strict=True)]
            out["paired"].append(
                dict(
                    mode=mode,
                    metric=metric,
                    n=len(d),
                    old=mean(left),
                    new=mean(right),
                    **interval([r["case"] for r in subset], d),
                    positive=sum(x > 0 for x in d),
                    negative=sum(x < 0 for x in d),
                    p=signed_p(d),
                    holm_success=None,
                )
            )

        stat("success", pairs, *[[int(r[key] == "ok") for r in pairs] for key in METHODS])
        rr = [r for r in pairs if r["shared"]]
        for key in ("cpu", "wall", "nodes", "coarse", "edges"):
            stat(
                key, rr, *[[r[k + "_" + key] / r["shared"] for r in rr] for k in ("old", "new")]
            )
    primary = [r for r in out["paired"] if r["metric"] == "success"]
    for r, p in zip(primary, holm([r["p"] for r in primary]), strict=True):
        r["holm_success"] = p


def config():
    return dict(
        cfg=asdict(CFG),
        limits=LIMITS,
        cap=CAP,
        sources={g: _digest(read(snapshot(g))) for g in "ab"},
    )


def main(raw):
    out = defaultdict(list)
    meta = config()
    if raw:
        ROOT.mkdir(exist_ok=True)
    for c in [*CASES, *AUDIT]:
        path = ROOT / f"{c}.json.gz"
        modes = LIMITS if c in CASES else ("audit",)
        if raw:
            data = {
                mode: {m: read(raw / f"{c}_{mode}_{m}.json.gz") for m in METHODS}
                for mode in modes
            }
        else:
            rec = read(path)
            assert rec["meta"] == meta
            data = rec["data"]
        assert set(data) == set(modes)
        ref = data[next(iter(modes))]["original"]
        for mode in modes:
            verify(out, mode, c, data[mode], ref, meta["sources"])
        if c in CASES:
            for m in METHODS:
                for x, y in common(data["main"][m], data["long"][m]):
                    assert all(_encode(x[k]) == _encode(y[k]) for k in FIELDS)
        if raw:
            _save(path, dict(meta=meta, data=data))
    describe(out)
    for name, rows in out.items():
        verify_csv(ROOT, name, rows, bool(raw))
    print("verified", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    main(parser.parse_args().raw)
