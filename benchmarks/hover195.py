"""Reproduce the R195 geometry audit and paired cost/quality tables."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import beta

from benchmarks.flight_trials import verify_csv
from benchmarks.hover182_stats import interval, signed_p
from benchmarks.hover192 import metadata, play, ranking
from benchmarks.hover194 import SAME, agreement, check_run, labels
from benchmarks.hover195_geometry import combine, geometry
from benchmarks.hover195_paths import full_counts, inspect_arm
from experiments.hover180 import Hover, read
from experiments.hover194 import ROOT as R194
from experiments.hover195 import ARMS, CASES, HISTORY, NEW, ROOT, TRACE
from experiments.hover195_switch import STEP, SWITCH, picks
from namp.coordinates import FineFrame
from namp.training import _save


def stage(folder, c):
    f = {a: read(folder / f"{c}_{a}.json.gz") for a in ARMS}
    t = {a: read(folder / f"trace_{c}_{a}.json.gz") for a in TRACE}
    for v in t.values():
        v["details"] = {"decision": v["details"]["decision"]}
    z = dict(flights=f, traces=t)
    if c in NEW:
        z["labels"] = [
            read(folder / f"return_{c}_{j}.json.gz") for j in range(len(Hover.actions))
        ]
    if len(set(picks(f).values())) > 1:
        z["switch"] = [
            read(folder / f"switch_{c}_{j}.json.gz") for j in range(len(Hover.actions))
        ]
    return z


def at_switch(c, data):
    f = data["flights"]
    choices = picks(f)
    changed = len(set(choices.values())) > 1
    assert changed == ("switch" in data)
    ref = f["base"]["records"]
    for a in SWITCH[1:]:
        assert min(STEP, len(ref)) == min(STEP, len(f[a]["records"]))
        for r, o in zip(f[a]["records"][:STEP], ref[:STEP], strict=True):
            assert all(r[k] == o[k] for k in SAME)
        assert (len(ref) > STEP) == (len(f[a]["records"]) > STEP)
    values = []
    if changed:
        for j, (act, item) in enumerate(zip(Hover.actions, data["switch"], strict=True)):
            assert (
                item["case"] == c and item["j"] == j and item["source"] == f["base"]["source"]
            )
            rs = item["records"]
            assert rs[STEP]["action"] == act
            assert [r["action"] for r in rs[:STEP]] == [r["action"] for r in ref[:STEP]]
            values.append(play(c, rs, True)[1])
    row = dict(case=c, reached=int(bool(choices)), reranked=int(changed))
    for a in SWITCH:
        row[a] = choices.get(a)
        row[a + "_hit"] = int(values[choices[a]] == max(values)) if changed else None
    return row


def verify(c, data, meta, out):
    f, t = data["flights"], data["traces"]
    assert set(f) == set(ARMS) and set(t) == set(TRACE)
    base = f["base"]
    lab = dict(flights={"d12": base})
    if c in HISTORY:
        prev = read(R194 / f"{c}.json.gz")
        for a, b in (("base", "d12"), ("cut8", "d8")):
            agreement(c, f[a], prev["flights"][b], SAME)
        lab["labels"] = prev.get("labels")
    else:
        lab["labels"] = data["labels"]
    gain, ok, log = labels(c, lab)
    out["labels"].extend(log)
    out["switch"].append(at_switch(c, data))
    out["_geos"][c] = geometry(base, FineFrame(base["used"], base["origin"]), Hover(c))
    for k in ("6", "8"):
        # The first fine pass sees exactly the same state and no prior coarse writes.
        left, right = (t[a + k]["graphs"][0] for a in ("cut", "bridge"))
        assert left[0] == right[0] and left[1]["exp"] == right[1]["exp"]
    first = {}
    for a in ARMS:
        z = f[a]
        assert z["variant"] == a
        stats = check_run(c, "d12", z, base, meta)
        stats.pop("depth")
        stats["arm"] = a
        rs = z["records"]
        if a in TRACE:
            first[a] = inspect_arm(z, t[a], t["base"])
        stats.update(first.get(a, first["base"]))
        stats.update(full_counts(z))
        stats.update(ranking(rs[0]["q"][: len(Hover.actions)], gain, ok))
        stats["step_calls"] = stats["calls"] / stats["attempts"]
        stats["step_ms"] = stats["cpu_ms"] / stats["attempts"]
        stats["first_calls"] = rs[0]["calls"]
        stats["first_ms"] = rs[0]["cpu"] * 1000
        stats["first_action_change"] = int(rs[0]["action"] != base["records"][0]["action"])
        stats["first_top_change"] = int(stats["top"] != np.argmax(base["records"][0]["q"][:17]))
        out["episodes"].append(stats)
        out["_times"][c, a] = [r["cpu"] * 1000 for r in rs]


def bounds(losses, n):
    # One-sided bound on loss risk, ignoring all wins, under independent i.i.d. pairs.
    return 1.0 if losses == n else float(beta.ppf(0.95, losses + 1, n - losses))


def make_pair(name, ids, left, right, metric, d):
    assert len(d) == len(ids)
    lost = sum(v < 0 for v in d)
    return dict(
        panel=name,
        left=left,
        right=right,
        metric=metric,
        n=len(d),
        **interval(ids, d),
        positive=sum(v > 0 for v in d),
        negative=lost,
        tied=sum(v == 0 for v in d),
        p=signed_p(d),
        loss_upper95=bounds(lost, len(d)) if metric in ("hit", "ok", "switch_hit") else None,
    )


def totals(name, arm, rows, times):
    def total(k):
        return sum(r[k] for r in rows)

    d = np.array([v for r in rows for v in times[r["case"], arm]])
    assert len(d) == total("attempts")
    return dict(
        panel=name,
        arm=arm,
        n=len(rows),
        **{
            k: total(k)
            for k in (
                "ok",
                "timeout",
                "hit",
                "top3",
                "success",
                "attempts",
                "calls",
                "rounds",
                "first_rounds",
                "first_top_change",
                "first_action_change",
                "eligible",
                "raw_extra",
                "extra",
                "aligned",
                "matched",
                "any_extra",
                "boundary",
                "longer",
                "out_of_time",
                "extra_layers",
            )
        },
        **{
            k: mean(r[k] for r in rows)
            for k in (
                "concordance",
                "loss",
                "fine",
                "coarse",
                "top_strict",
                "best",
                "first_calls",
                "first_ms",
            )
        },
        step_calls=total("calls") / len(d),
        step_ms=float(d.mean()),
        p95_ms=float(np.quantile(d, 0.95)),
        within150=float((d <= 150).mean()),
        peak_ms=float(d.max()),
        peak_calls=max(r["max_calls"] for r in rows),
        fine_adv=total("fine_adv") / len(d),
        coarse_adv=total("coarse_adv") / len(d),
    )


def summarize(out):
    idx = {(z["case"], z["arm"]): z for z in out["episodes"]}
    assert len(idx) == len(CASES) * len(ARMS)
    sw = {z["case"]: z for z in out["switch"]}
    for name, cases in (("history", HISTORY), ("new", NEW), ("all", CASES)):
        combine(name, cases, out["_geos"], out)
        for a in ARMS:
            r = totals(name, a, [idx[c, a] for c in cases], out["_times"])
            if a == "base":
                ref = r
            r["saved_calls"] = 1 - r["step_calls"] / ref["step_calls"]
            r["saved_cpu"] = 1 - r["step_ms"] / ref["step_ms"]
            out["summary"].append(r)
        for left, right in [
            *((a, "base") for a in ARMS[1:]),
            ("bridge8", "cut8"),
            ("bridge6", "cut6"),
            ("lateBridge", "lateCut"),
        ]:
            for k in (
                "ok",
                "hit",
                "loss",
                "concordance",
                "step_calls",
                "step_ms",
                "first_calls",
                "first_ms",
                "best",
                "fine",
                "coarse",
            ):
                d = [idx[c, left][k] - idx[c, right][k] for c in cases]
                out["paired"].append(make_pair(name, cases, left, right, k, d))
            if left in SWITCH:
                ids = [c for c in cases if sw[c]["reached"]]
                if ids:
                    d = [
                        (sw[c][left + "_hit"] or 0) - (sw[c][right + "_hit"] or 0) for c in ids
                    ]
                    out["paired"].append(make_pair(name, ids, left, right, "switch_hit", d))


def main(raw):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    meta = metadata()
    out = defaultdict(list)
    out["_geos"], out["_times"] = {}, {}
    if raw:
        ROOT.mkdir(exist_ok=True)
    for c in CASES:
        path = ROOT / f"{c}.json.gz"
        data = stage(raw, c) if raw else read(path)
        verify(c, data, meta, out)
        if raw:
            _save(path, data)
    summarize(out)
    del out["_times"], out["_geos"]
    for k, v in out.items():
        verify_csv(ROOT, k, v, bool(raw))
    print("verified", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path)
    main(ap.parse_args().raw)
