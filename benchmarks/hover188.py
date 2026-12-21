"""Recompute R188 measurements, verify query counters and independently replay all flights."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from benchmarks.flight_trials import verify_csv
from benchmarks.hover182_verify import crosscheck
from benchmarks.hover184 import config
from benchmarks.hover184_verify import check_meta, inspect, replay
from benchmarks.hover185 import compare, summarize
from experiments.hover180 import read
from experiments.hover188 import CASES, ENGINES, LIMITS, MODES, ROOT
from namp.training import _save


def stage(folder, c):
    return {m: {k: read(folder / f"{c}_{m}_{k}.json.gz") for k in ENGINES} for m in MODES}


def mapping(out, c, mode, z):
    prev = {}
    n = 0
    for r in z["records"]:
        if r["stop"]:
            break
        cur = r["mapping"]
        delta = {k: v - prev.get(k, 0) for k, v in cur.items()}
        assert all(isinstance(v, int) and v >= 0 for v in delta.values())
        assert delta["bound"] >= delta["batched"] >= 8 * delta["batches"]
        assert delta["possible"] >= delta["rebound"]
        n += 1
        prev = cur
    if n:
        out["mapping"].append(dict(case=c, mode=mode, delivered=n, **prev))


def verify(out, c, data, meta):
    a, b = ENGINES
    ref = data["audit"][a]
    assert set(data) == set(MODES)
    for m in MODES:
        assert set(data[m]) == set(ENGINES)
        for k, z in data[m].items():
            check_meta(z, ref, c, "on_all", meta["sources"])
            assert z["engine"] == k
    for k in ENGINES:
        tr = data["audit"][k]
        diag = inspect(defaultdict(list), tr)
        out["audit"].append(dict(engine=k, **diag))
        for mode in LIMITS:
            result = replay(out, data[mode][k], mode, tr, diag)
            result["arm"] = k
        crosscheck(data["main"][k], data["long"][k])
    opt = data["audit"][b]
    assert ref["stop"] == opt["stop"]
    if ref["stop"] is None:
        assert ref["graphs"] == opt["graphs"] and ref["candidates"] == opt["candidates"]
        assert ref["details"] == {k: v for k, v in opt["details"].items() if k != "mapping"}
        assert ref["action"] == opt["action"] and ref["calls"] == opt["calls"]
        metrics = opt["details"]["mapping"]
        assert 0 <= opt["scalar_queries"] <= metrics["bound"] - metrics["batched"]
        out["queries"].append(
            dict(
                case=c,
                before=ref["scalar_queries"],
                **metrics,
                candidates=len(ref["candidates"]),
                calls=ref["calls"],
                revision=ref["details"]["revision"],
            )
        )
    for mode in LIMITS:
        group = data[mode]
        row = compare(c, mode, a, b, group)
        assert (
            row["common"]
            == row["equal_actions"]
            == row["equal_decisions"]
            == row["equal_calls"]
        )
        for x, y in zip(group[a]["records"], group[b]["records"]):
            if "cpu" in (x["stop"], y["stop"]):
                break
            assert x["stop"] == y["stop"]
            # Compare every deterministic field, including work, PUCT and region revisions.
            omit = {"cpu", "wall", "mapping"}
            assert {k: v for k, v in x.items() if k not in omit} == {
                k: v for k, v in y.items() if k not in omit
            }
        out["prefixes"].append(row)
        mapping(out, c, mode, group[b])


def check_supplement(out):
    """Check the off-clock samples against the saved runs. No RSS assumptions."""

    def rows(name):
        with (ROOT / (name + ".csv")).open(newline="", encoding="utf-8") as f:
            return [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]

    totals = defaultdict(list)
    for r in rows("flight_queries"):
        series = totals[r["case"]]
        assert r["step"] == len(series) + 1 and r["before"] >= 0
        series.append(r)
    assert list(totals) == list(CASES)
    for r in out["mapping"]:
        if r["mode"] == "long":
            series = totals[r["case"]]
            assert len(series) == r["delivered"]
            for key in ("bound", "batched", "batches", "possible", "rebound"):
                assert sum(x[key] for x in series) == r[key]
    for r, q in zip(rows("memory"), out["queries"], strict=True):
        assert r["case"] == q["case"] and r["ordinary"] == q["bound"]
        assert r["fixed"] >= 0 and r["batch_bytes"] > 0
        assert r["cache_bytes"] == r["live_bytes"] - r["mapped_bytes"] > 0


def main(raw):
    meta = config()
    meta["variants"] = {"on_all": meta["variants"]["on_all"]}
    meta["engines"] = list(ENGINES)
    out = defaultdict(list)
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
    summarize(out, CASES, ENGINES)
    for name, rows in out.items():
        verify_csv(ROOT, name, rows, bool(raw))
    if not raw:
        check_supplement(out)
    print("verified", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    main(parser.parse_args().raw)
