"""Recompute paired R189 flight metrics, including strict physical replay."""

import argparse
from collections import defaultdict
from pathlib import Path

from benchmarks.flight_trials import verify_csv
from benchmarks.hover182_verify import crosscheck
from benchmarks.hover184 import config
from benchmarks.hover184_verify import check_meta, inspect, replay
from benchmarks.hover185 import compare, summarize
from experiments.hover180 import read
from experiments.hover188 import ROOT as ARCHIVE
from experiments.hover189 import ARMS, CASES, LIMITS, MODES, PREVIOUS, ROOT
from namp.training import _save


def stage(folder, c):
    return {m: {k: read(folder / f"{c}_{m}_{k}.json.gz") for k in ARMS} for m in MODES}


def verify(out, c, data, meta, *, repeat=False):
    limits = ("long",) if repeat else LIMITS
    modes = ("long", "audit") if repeat else MODES
    ref = data["audit"]["mapped"]
    assert set(data) == set(modes)
    for m in modes:
        assert set(data[m]) == set(ARMS)
        for k, z in data[m].items():
            check_meta(z, ref, c, ARMS[k], meta["sources"])
            assert z["engine"] == k
    for k in ARMS:
        tr = data["audit"][k]
        diag = inspect(defaultdict(list), tr)
        out["audit"].append(dict(engine=k, **diag))
        if k == "direct":
            for levels in tr["graphs"]:
                for graph in levels:
                    assert all(
                        len(edges) == 1 and edges[0][2] == 1 for _, _, edges in graph["rows"]
                    )
        for mode in limits:
            z = data[mode][k]
            result = replay(out, z, mode, tr, diag)
            result["arm"] = k
            if k == "direct":
                assert result["added"] == result["interpolations"] == 0
                prev = 0
                for r in z["records"]:
                    if r["stop"]:
                        break
                    d = r["direct"]
                    assert d["banks"] == d["refinements"] == 0
                    assert d["rows"] - prev == r["metrics"]["oracle_samples"]
                    assert d["rows"] == r["reuse"]["oracle_samples"]
                    prev = d["rows"]
        if not repeat:
            crosscheck(data["main"][k], data["long"][k])
    for mode in limits:
        out["prefixes"].append(compare(c, mode, *ARMS, data[mode]))


def repeat188(raw, meta):
    folder = ROOT / "repeat188"
    if raw:
        folder.mkdir(exist_ok=True)
    records = []
    for c in PREVIOUS:
        path = folder / f"{c}.json.gz"
        archive = read(ARCHIVE / path.name)["data"]
        if raw:
            direct = {m: read(raw / f"{c}_{m}_direct.json.gz") for m in ("long", "audit")}
        else:
            rec = read(path)
            assert rec["meta"] == meta
            direct = rec["direct"]
        data = {
            m: dict(mapped=archive[m]["mapped"], direct=direct[m]) for m in ("long", "audit")
        }
        out = defaultdict(list)
        verify(out, c, data, meta, repeat=True)
        a, b = out["episodes"]
        records.append(
            dict(
                case=c,
                previous=a["ok"],
                direct=b["ok"],
                exit=b["exit"],
                cut=b["cut"],
                timeout=b["timeout"],
                steps=b["steps"],
                calls=b["calls"],
            )
        )
        if raw:
            _save(path, dict(meta=meta, direct=direct))
    verify_csv(ROOT, "repeat188", records, bool(raw))
    print(
        "repeat188",
        {
            k: sum(r[k] for r in records)
            for k in ("previous", "direct", "exit", "cut", "timeout", "steps")
        },
    )


def main(raw):
    meta = config()
    meta["variants"] = {a: meta["variants"][a] for a in ARMS.values()}
    meta["engines"] = ARMS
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
    summarize(out, CASES, tuple(ARMS))
    for name, rows in out.items():
        verify_csv(ROOT, name, rows, bool(raw))
    repeat188(raw, meta)
    print("verified", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    main(parser.parse_args().raw)
