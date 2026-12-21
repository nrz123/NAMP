"""Verify the R190 planning probes against R189 and independent MuJoCo replay."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from benchmarks.flight_trials import verify_csv
from benchmarks.hover182_stats import interval, signed_p
from experiments.hover180 import CAP, Hover, read
from experiments.hover190 import ARCHIVE, CASES, MODES, ROOT, STAGES
from namp.training import _save

BENCH = ("base", "reuse", "gradient")


def verify(c, data):
    ref = read(ARCHIVE / f"{c}.json.gz")["data"]["long"]["direct"]
    assert set(data) == set(MODES)
    for mode, x in data.items():
        assert x["source"] == ref["source"] and (x["case"], x["mode"], x["init"]) == (
            c,
            mode,
            57,
        )
        rows = x["records"]
        env = Hover(c)
        assert 1 <= len(rows) <= env.limit
        if mode != "gradient":
            assert len(rows) == len(ref["records"])
        for i, r in enumerate(rows):
            assert not env.event(env.s)
            assert 0 < r["calls"] <= CAP and r["cpu_ns"] > 0
            assert np.max(np.abs(r["action"])) <= 1
            env.step(r["action"])
            np.testing.assert_array_equal(env.s, r["state"])
            if mode != "gradient":
                expected = ref["records"][i]
                for k in ("state", "decision", "calls", "action"):
                    assert r[k] == expected[k], (mode, c, i, k)
            stats = r["stats"]
            assert all(v >= 0 for v in stats.values())
            if mode in BENCH:
                assert stats["gc"] <= r["cpu_ns"] <= 3_000_000_000
            if mode == "time":
                assert set(stats) <= {s for _, _, s in STAGES} | {"gc", "other"}
            if mode == "count":
                assert stats["score_rows"] == stats["score_used"] + stats["score_unused"]
                assert (
                    stats["direct_rows"]
                    == stats["oracle_samples"]
                    == expected["metrics"]["oracle_samples"]
                )
                assert stats["fits"] == expected["fits"]
                assert stats["prior"] == expected["metrics"]["prior_calls"]
                assert not any(
                    stats[k]
                    for k in (
                        "coarse_frontier_added",
                        "interpolated_points_built",
                        "sample_refinements",
                    )
                )
        assert env.steps == env.limit or env.event(env.s)
        assert x["ok"] == int(env.steps == env.limit and not env.event(env.s))


def compare(c, x, y):
    left, right = x["records"], y["records"]
    common = equal = digest = 0
    before = after = 0
    first_change = None
    for a, b in zip(left, right):
        common += 1
        before += a["cpu_ns"]
        after += b["cpu_ns"]
        digest += a["decision"] == b["decision"]
        if a["action"] != b["action"]:
            first_change = common
            break
        equal += 1
        assert a["state"] == b["state"]
    return dict(
        case=c,
        mode=y["mode"],
        common=common,
        equal=equal,
        digest=digest,
        first_change=first_change,
        base_ms=before / common / 1e6,
        variant_ms=after / common / 1e6,
        base_ok=x["ok"],
        variant_ok=y["ok"],
    )


def timings(rows):
    t = np.array([r["cpu_ns"] for r in rows]) / 1e6
    gc_ms = np.array([r["stats"].get("gc", 0) for r in rows]) / 1e6
    return dict(
        steps=len(rows),
        ms=float(t.mean()),
        median_ms=float(np.median(t)),
        p95_ms=float(np.quantile(t, 0.95)),
        max_ms=float(t.max()),
        within150=int((t <= 150).sum()),
        over300=int((t > 300).sum()),
        gc100=int((gc_ms >= 100).sum()),
        slow_with_gc=int(((t > 300) & (gc_ms >= 100)).sum()),
        calls=mean(r["calls"] for r in rows),
        gc_ms=mean(r["stats"].get("gc", 0) for r in rows) / 1e6,
        execute_ms=mean(r["execute_ns"] for r in rows) / 1e6,
    )


def summarize(groups):
    out = defaultdict(list)

    def rows(m):
        return [r for d in groups for r in d[m]["records"]]

    clocks = Counter()
    counts = Counter()
    for c, group in zip(CASES, groups, strict=True):
        verify(c, group)
        for r in group["time"]["records"]:
            clocks.update(r["stats"])
        for r in group["count"]["records"]:
            counts.update(r["stats"])
        for m in BENCH:
            x = group[m]
            states = x["records"][-1]["stats"]
            out["episodes"].append(
                dict(
                    case=c,
                    mode=m,
                    ok=x["ok"],
                    **timings(x["records"]),
                    states=states["states"],
                    regions=states["regions"],
                    index_bytes=group["count"]["records"][-1]["stats"]["state_index_bytes"]
                    if m == "base"
                    else None,
                )
            )
            if m != "base":
                out["prefixes"].append(compare(c, group["base"], x))
    n = len(rows("time"))
    for name, value in clocks.most_common():
        out["stages"].append(
            dict(stage=name, ms=value / n / 1e6, pct=100 * value / sum(clocks.values()))
        )
    for key in sorted(counts):
        out["counts"].append(dict(metric=key, total=counts[key]))
    for m in (*BENCH, "time"):
        out["summary"].append(
            dict(mode=m, ok=sum(d[m]["ok"] for d in groups), **timings(rows(m)))
        )
    for m in BENCH[1:]:
        pairs = [r for r in out["prefixes"] if r["mode"] == m]
        diffs = [r["variant_ms"] - r["base_ms"] for r in pairs]
        out["paired"].append(
            dict(
                mode=m,
                faster=sum(d < 0 for d in diffs),
                p=signed_p(diffs),
                common=sum(r["common"] for r in pairs),
                equal=sum(r["equal"] for r in pairs),
                digest=sum(r["digest"] for r in pairs),
                changed_flights=sum(r["first_change"] is not None for r in pairs),
                changed_outcomes=sum(r["base_ok"] != r["variant_ok"] for r in pairs),
                base_ms=mean(r["base_ms"] for r in pairs),
                variant_ms=mean(r["variant_ms"] for r in pairs),
                **interval(CASES, diffs),
            )
        )
    return out


def main(raw):
    if raw:
        ROOT.mkdir(exist_ok=True)
    data = []
    for c in CASES:
        path = ROOT / f"{c}.json.gz"
        group = {m: read(raw / f"{c}_{m}.json.gz") for m in MODES} if raw else read(path)
        data.append(group)
    result = summarize(data)
    if raw:
        for c, group in zip(CASES, data, strict=True):
            _save(ROOT / f"{c}.json.gz", group)
    for k, res in result.items():
        verify_csv(ROOT, k, res, bool(raw))
    print("verified", {k: len(rows) for k, rows in result.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    main(parser.parse_args().raw)
