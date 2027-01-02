"""Repeat a fixed seed subset sequentially, with one CPU affinity and both checkpoints."""

import argparse
import csv
import gc
import os
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight240 import run
from benchmarks.flight242_summary import same_history
from benchmarks.flight249 import ARMS, COLUMNS, SCOPES, cases, flight
from experiments.hover181_warm import preload


def subset(parity):
    # Four seeds per hard stratum, chosen without inspecting case outcomes.
    keep = {s for name, seeds in SCOPES if name != "ordinary" for s in seeds[:4]}
    for shard in range(parity, 8, 2):
        for case in cases(shard):
            if case[2] in keep:
                yield case


def check(source, folder, *, design=subset, arms=ARMS, expected=64, extra_source=None):
    initial = trials(source.glob("*.csv"), COLUMNS)
    if extra_source is not None:
        extra = trials(extra_source.glob("*.csv"), COLUMNS)
        assert initial.keys().isdisjoint(extra)
        initial.update(extra)
    data = trials(folder.glob("stream*.csv"), COLUMNS)
    keys = [(name, s, t) for i in (0, 1) for name, _, s, t, _ in design(i)]
    assert len(set(keys)) == len(keys) == expected
    assert set(data) == {(*k, a) for k in keys for a in arms}
    records = []
    for key in sorted(data):
        before, after = initial[key], data[key]
        for x, y in zip(before, after):
            if x["cut"] or y["cut"]:
                break
            same_history(x, y)
        if not (before[-1]["cut"] or after[-1]["cut"]):
            assert len(before) == len(after)
        for label, seq in (("primary", before), ("serial", after)):
            values = [float(r["cpu"]) for r in seq]
            first = next((v for v, r in zip(values, seq) if r["full"] == "1"), "")
            records.append(
                dict(
                    scene=key[0],
                    seed=key[1],
                    task=key[2],
                    arm=key[3],
                    source=label,
                    decision_cpu=sum(values),
                    first_full=first,
                    decisions=len(values),
                    over150ms=sum(v > 0.15 for v in values),
                    cut=seq[-1]["cut"],
                    calls=sum(int(r["calls"]) for r in seq),
                    success=int(seq[-1]["event"] == "1"),
                )
            )
    return records


def rerun(root, folder, *, design=subset, rollout=flight):
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    folder.mkdir(exist_ok=True, parents=True)
    preload()
    for i in (0, 1):
        model = restore(root, 226101 + i)
        gc.collect()
        run(model, folder, f"stream{i}", design=lambda _, i=i: design(i), rollout=rollout)
        del model


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path)
    args = ap.parse_args()
    if args.root:
        rerun(args.root, args.folder)
    rows = check(args.source, args.folder)
    dest = args.folder / "comparison.csv"
    if args.root:
        write(dest, rows)
    else:
        with dest.open(newline="") as fp:
            assert list(csv.DictReader(fp)) == [{k: str(v) for k, v in r.items()} for r in rows]
