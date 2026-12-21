"""Reproduce R191 paired costs and verify both control policies by replay."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from benchmarks.flight_trials import verify_csv
from benchmarks.hover182_verify import crosscheck
from benchmarks.hover184 import config
from benchmarks.hover184_verify import check_meta, inspect, replay
from benchmarks.hover185 import compare, summarize
from experiments.hover180 import Hover, read
from experiments.hover191 import ARMS, BLEND, CASES, LIMITS, MODES, ROOT
from namp.coordinates import FineFrame, nearest_vertex
from namp.training import _save


def stage(folder, c):
    return {m: {k: read(folder / f"{c}_{m}_{k}.json.gz") for k in ARMS} for m in MODES}


def check_average(tr):
    """Independently replay representative controls and reconstruct first-step weights."""
    e = Hover(tr["case"])
    frame = FineFrame(tr["used"], tr["origin"])
    choices = tr["candidates"][: len(e.actions)]
    np.testing.assert_array_equal([a for a, _ in choices], e.actions)

    def unsafe(action):
        t = e.transition(e.s, action)
        center = frame.physical(nearest_vertex(frame.local(t)))
        return e.event(t) < 0 or e.region_anchor(center) == -1.0

    safe = sorted([(a, v) for a, v in choices if not unsafe(a)], key=lambda p: -p[1])
    log = tr["details"]["final_blend"]
    if not safe:
        assert log["action"] is None and not log["contributors"]
        return
    selected = [(a, v) for a, v in safe[: BLEND.top_k] if v >= safe[0][1] - BLEND.gap]
    w = [np.exp((v - safe[0][1]) / BLEND.temperature) for a, v in selected]
    control = np.average([a for a, v in selected], axis=0, weights=w)
    assert log["contributors"] == len(selected)
    np.testing.assert_allclose(control, log["action"], atol=5.1e-8, rtol=0)
    assert log["rejected"] == unsafe(log["action"])
    assert tr["action"] == (safe[0][0] if log["rejected"] else log["action"])


def verify(out, c, data, meta):
    ref = data["audit"]["legacy_fit"]
    assert set(data) == set(MODES)
    for m in MODES:
        assert set(data[m]) == set(ARMS)
        for k, z in data[m].items():
            check_meta(z, ref, c, ARMS[k], meta["sources"])
            assert z["rule"] == k
    for k in ARMS:
        tr = data["audit"][k]
        diag = inspect(defaultdict(list), tr)
        out["audit"].append(dict(rule=k, **diag))
        if k == "weighted" and not tr["stop"]:
            assert not diag["solves"]
            check_average(tr)
        for mode in LIMITS:
            z = data[mode][k]
            result = replay(out, z, mode, tr, diag)
            result["arm"] = k
            assert result["added"] == result["interpolations"] == 0
            counts = Counter()
            prev = 0
            for r in z["records"]:
                if r["stop"]:
                    break
                d = r["direct"]
                assert d["banks"] == d["refinements"] == 0
                assert d["rows"] - prev == r["metrics"]["oracle_samples"]
                assert d["rows"] == r["reuse"]["oracle_samples"]
                prev = d["rows"]
                counts["within150"] += int(r["cpu"] <= 0.15)
                if k == "weighted":
                    assert not r["fits"]
                    b = r["final_blend"]
                    n = b["contributors"]
                    assert 0 <= n <= BLEND.top_k
                    counts["multiple"] += int(n > 1)
                    counts["single"] += int(n == 1)
                    counts["no_safe"] += int(n == 0)
                    counts["rejected"] += int(b["rejected"])
                    counts["executed_mix"] += int(
                        n > 1 and not b["rejected"] and r["action"] == b["action"]
                    )
                    assert (
                        0
                        <= r["blend"]["root_candidates"]
                        <= r["blend"]["candidates"]
                        <= r["blend"]["evaluations"]
                    )
            out["controls"].append(
                dict(
                    case=c,
                    mode=mode,
                    rule=k,
                    steps=result["steps"],
                    fits=result["fits"],
                    novel=result["novel"],
                    **{
                        a: counts[a]
                        for a in (
                            "multiple",
                            "single",
                            "no_safe",
                            "rejected",
                            "executed_mix",
                            "within150",
                        )
                    },
                )
            )
        crosscheck(data["main"][k], data["long"][k])
    for m in LIMITS:
        out["prefixes"].append(compare(c, m, *ARMS, data[m]))


def latency(batches):
    """Pool delivered steps only. Graph and candidate counters are cumulative per episode."""
    for mode in LIMITS:
        for rule in ARMS:
            flights = batches[mode, rule]
            delivered = [[r for r in flight if not r["stop"]] for flight in flights]
            last = [flight[-1] for flight in delivered if flight]
            steps = [r for flight in delivered for r in flight]
            row = dict(
                mode=mode,
                rule=rule,
                steps=len(steps),
                graph_patches=sum(r["reuse"]["graph_patches"] for r in last),
                excluded_in_planning=sum(r.get("blend", {}).get("failures", 0) for r in last),
            )
            for clock in ("cpu", "wall"):
                times = np.asarray([r[clock] for r in steps])
                row[f"{clock}_within150"] = int(np.sum(times <= 0.15))
                for percentile in (50, 95):
                    row[f"{clock}_p{percentile}_ms"] = float(
                        np.percentile(times * 1000, percentile)
                    )
            yield row


def main(raw):
    meta = config()
    meta["variants"] = {
        "legacy_fit": meta["variants"]["off_all"],
        "weighted": dict(**meta["variants"]["off_none"], blend=asdict(BLEND)),
    }
    meta["core"].pop("fit")
    meta["core"]["interp_budget"] = 0
    out = defaultdict(list)
    batches = defaultdict(list)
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
        for mode in LIMITS:
            for rule in ARMS:
                batches[mode, rule].append(data[mode][rule]["records"])
        if raw:
            _save(path, dict(meta=meta, data=data))
    summarize(out, CASES, tuple(ARMS))
    out["latency"] = list(latency(batches))
    for k, rows in out.items():
        verify_csv(ROOT, k, rows, bool(raw))
    print("verified", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    main(parser.parse_args().raw)
