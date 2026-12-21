"""Measure four storage layouts on identical 12-D reads and writes, separate from planning."""

import argparse
from dataclasses import fields, is_dataclass
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, median
from sys import getsizeof
from time import process_time_ns

from benchmarks.flight_trials import verify_csv
from experiments.hover180 import read
from experiments.hover187 import BASE, CASES, ROOT
from namp.coordinates import FineFrame
from namp.partition import Partition
from namp.regions import Estimate, RegionField
from namp.training import _digest, _save

MODES = ("overlap", "compact", "split", "merge")
REPEATS = 3


def retained(obj):
    """Deep Python bytes reachable from the store. Count shared objects only once."""
    seen = set()

    def size(o):
        if id(o) in seen:
            return 0
        seen.add(id(o))
        n = getsizeof(o)
        if isinstance(o, dict):
            n += sum(size(k) + size(v) for k, v in o.items())
        elif isinstance(o, (list, tuple, set)):
            n += sum(map(size, o))
        elif is_dataclass(o) and not hasattr(o, "__dict__"):
            n += sum(size(getattr(o, f.name)) for f in fields(o))
        elif hasattr(o, "__dict__"):
            n += size(vars(o))
        return n

    return size(obj)


def replay(mode, steps, points, verify):
    explicit = mode in ("split", "merge")
    if explicit:
        store = Partition(12, merge=mode == "merge")
        lookup, put = store.lookup, store.store
    else:
        store = RegionField(FineFrame((1.0,) * 12, (0.0,) * 12))
        store.start_queries()
        lookup, put = store._latest, store._store
    cpu = 0
    peak = pruned = 0
    trace = []
    for ops, rows in steps:
        seen = []
        start = process_time_ns()
        for code in ops:
            if code < 0:
                seen.append(lookup(points[-code - 1]))
            else:
                put(*rows[code - 1])
        if explicit:
            store.finish_action()
        elif mode == "compact":
            pruned += store.finish_action(periodic=True)
        cpu += process_time_ns() - start
        if verify:
            trace.extend(None if r is None else (r.value, r.variance) for r in seen)
        count = len(store.boxes) if explicit else store.box_count
        peak = max(peak, count)
    result = dict(cpu_ns=cpu)
    if verify:
        result.update(
            final=count,
            max_end_step=peak,
            pruned=pruned,
            merged=store.merged if explicit else 0,
            retained=retained(store),
        )
    return result, trace


def measure(job):
    folder, c = job
    raw = read(folder / f"{c}.json.gz")
    points = list(map(tuple, raw["points"]))
    widths = list(map(tuple, raw["widths"]))
    steps = []
    logs = []
    revision = 0
    for t, s in enumerate(raw["steps"], 1):
        writes = []
        for i, j, v, var in s["writes"]:
            revision += 1
            writes.append((points[i], widths[j], Estimate(v, var, revision)))
        steps.append((s["ops"], writes))
        logs.append(
            dict(
                case=c,
                step=t,
                writes=len(writes),
                reads=len(s["ops"]) - len(writes),
                hits=s["hits"],
                inherited=s["inherited"],
                fused=s["fused"],
            )
        )
    reference = None
    records = {}
    for trial in range(REPEATS):
        start = (c + trial) % len(MODES)
        for mode in MODES[start:] + MODES[:start]:
            row, trace = replay(mode, steps, points, trial == 0)
            if trial == 0:
                if reference is None:
                    reference = trace
                assert trace == reference, (c, mode)
                assert len(trace) == sum(s["reads"] for s in logs)
                assert sum(r is not None for r in trace) == sum(s["hits"] for s in logs)
                records[mode] = dict(times=[], **row)
                del records[mode]["cpu_ns"]
            records[mode]["times"].append(row["cpu_ns"])
    print(c, revision, records["merge"]["final"], flush=True)
    return dict(
        case=c,
        source=raw["source"],
        trace=_digest(raw),
        reads=_digest(reference),
        steps=logs,
        results=records,
    )


def main(folder, workers=8):
    path = ROOT / "storage.json.gz"
    if folder:
        ROOT.mkdir(exist_ok=True)
        with get_context("fork").Pool(workers) as pool:
            data = pool.map(measure, [(folder, c) for c in CASES], chunksize=1)
    else:
        data = read(path)
    rows = []
    steps = []
    for case, z in zip(CASES, data, strict=True):
        ref = read(BASE / f"{case}.json.gz")["data"]["all_long"]["batch"]
        assert z["case"] == case and z["source"] == ref["source"]
        assert len(z["steps"]) == sum(not step["stop"] for step in ref["records"])
        assert len(z["reads"]) == len(z["trace"]) == 64
        for t, r in enumerate(z["steps"], 1):
            assert (case, t) == (r["case"], r["step"])
            assert 0 <= r["fused"] <= r["inherited"] <= r["hits"] <= r["reads"]
            if t == 1:
                assert not r["inherited"]
            steps.append(r)
        for mode in MODES:
            record = z["results"][mode]
            assert len(record["times"]) == REPEATS and min(record["times"]) > 0
            stats = {k: v for k, v in record.items() if k != "times"}
            assert 0 < stats["final"] <= stats["max_end_step"]
            rows.append(
                dict(case=case, mode=mode, **stats, median_ms=median(record["times"]) / 1e6)
            )
    summary = []
    for mode in MODES:
        subset = [r for r in rows if r["mode"] == mode]
        summary.append(
            dict(
                mode=mode,
                episodes=len(subset),
                **{
                    k: mean(r[k] for r in subset)
                    for k in (
                        "final",
                        "max_end_step",
                        "retained",
                        "median_ms",
                        "pruned",
                        "merged",
                    )
                },
            )
        )
    if folder:
        _save(path, data)
    for name, table in (("storage", rows), ("inheritance", steps), ("summary", summary)):
        verify_csv(ROOT, name, table, bool(folder))
    print("verified", len(rows), len(steps), sum(r["reads"] for r in steps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    main(args.traces, args.workers)
