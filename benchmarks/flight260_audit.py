"""Re-integrate actual controls, check accounting and rebuild R256's first full search."""

import argparse
import csv
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import read
from benchmarks.flight252_audit import episode, scene_check
from benchmarks.flight253_audit import inspect, shift_check
from benchmarks.flight254_audit import check_capacity
from benchmarks.flight255_audit import proposal
from benchmarks.flight256 import designs
from benchmarks.flight256_audit import rerank
from benchmarks.flight260 import ARMS, BATCHES, COLUMNS, cases, scopes


def checked(job):
    batch, key, order, seq = job
    cls = dict(designs())[key[0]]
    if key[0].startswith(("low", "high")):
        shift_check(key)
    else:
        scene_check(key, cls)
    records = []
    for arm in ARMS:
        run = seq[arm]
        stats = episode(
            key, cls, "R252" if arm == "R256" else arm, run, discovery_check=check_capacity
        )
        stats.update(arm=arm, order=order.index(arm) + 1, decisions=len(run))
        records.append(dict(batch=batch, **stats))
    counts = Counter()
    first = False
    for j, r in enumerate(seq["R256"]):
        if r["cut"]:
            break
        data = read(r)
        if int(r["full"]):
            assert int(r["iterations"]) >= 3
            counts.update(full=1, graphs=int(r["coarse_graphs"]), sweeps=int(r["iterations"]))
            if not first:
                first = True
                if "discovery" in data:
                    inspect(key, cls, seq["R256"], j, data, added=proposal, rerank=rerank)
                    counts["initial_checked"] += 1
                counts["first"] += 1
        else:
            assert int(r["iterations"]) == 0
            counts["fast"] += 1
    assert counts["full"] == records[0]["full"]
    return records, counts


def dataset(folder, batch):
    index = {s: n for n, ids in scopes(batch) for s in ids}
    for i in range(8):
        path = folder / batch / f"{i}.csv"
        spec = list(cases(batch, i))
        with path.open(newline="") as fp:
            actual = [
                (r["scene"], int(r["seed"]), r["task"], r["arm"])
                for r in csv.DictReader(fp)
                if r["step"] == "1"
            ]
        assert actual == [(n, s, t, a) for n, _, s, t, order in spec for a in order]
        raw = trials([path], COLUMNS)
        assert set(raw) == set(actual) and len(raw) == 360
        for n, _, s, t, order in spec:
            assert s in index
            yield batch, (n, s, t), order, {a: raw[n, s, t, a] for a in ARMS}


def audit(folder, out, batch, workers):
    out.mkdir(exist_ok=True, parents=True)
    records = []
    totals = Counter()
    with get_context("fork").Pool(workers) as pool:
        for rows, c in pool.imap(checked, dataset(folder, batch), chunksize=5):
            records.extend(rows)
            totals.update(c)
    assert len(records) == 2880 and totals["full"] + totals["fast"] == sum(
        r["executed"] for r in records if r["arm"] == "R256"
    )
    assert min(r["error"] for r in records) >= 0
    write(out / f"episodes_{batch}.csv", records)
    write(
        out / f"audit_{batch}.csv",
        [
            dict(
                batch=batch,
                flights=len(records),
                max_error=max(r["error"] for r in records),
                **{
                    k: totals[k]
                    for k in ("first", "initial_checked", "full", "fast", "graphs", "sweeps")
                },
            )
        ],
    )
    print(batch, len(records), totals, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--batch", choices=BATCHES)
    ap.add_argument("--workers", type=int, default=5)
    opts = ap.parse_args()
    for b in (opts.batch,) if opts.batch else BATCHES:
        audit(opts.folder, opts.out, b, opts.workers)
