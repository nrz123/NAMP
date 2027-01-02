"""Fit on R258 alone. Evaluate first-search forecasts under fresh, withheld winds."""

import argparse
import csv
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight258 import designs
from namp.advance_review import proposal
from namp.deadline import guarded_recovery
from namp.rolling_recovery import programs
from scenarios.flight252 import HorizonFlight
from scenarios.flight259 import features, passed, plane

DRAWS = 8


def jobs(source, arm):
    for path in sorted((source / "traces").glob(arm + "_*.csv")):
        with path.open(newline="") as fp:
            for r in csv.DictReader(fp):
                if r["step"] != "1" or not r["audit"]:
                    continue
                z = json.loads(r["audit"])
                if z.get("advance", {}).get("mode") == "tested":
                    yield r["scene"], int(r["seed"]), r["task"], z


def batch(job):
    ix, (scene, seed, task, z), base = job
    env = dict(designs())[scene](seed, task)
    env.ceiling = 100000
    g = HorizonFlight(env)
    g.observe(env.s, None)
    fs = list(dict.fromkeys(guarded_recovery(env.limit, (-1, 1))))
    if z["discovery"]["extra"]:
        fs += list(dict.fromkeys(programs(env.limit, g.section(env.s, env.limit)[3], 0.0)))
    a = z["advance"]
    assert len(fs) == a["index"]
    fs.append(proposal(fs[a["parent"]], a["sign"]))
    records = []
    selected = dict((i, n) for i, n, _ in z["options"])
    for i, *_ in z.get("ready", {}).get("rows", []):
        selected.setdefault(i, 0)
    # The nominal route and its coarse prefix are recorded before any random winds.
    for i, n in sorted(selected.items()):
        f = fs[i]
        x = env.s.copy()
        path = []
        for t in range(env.limit):
            x = env.predict_many([x], [f.action(g, x, t)])[0]
            path.append(x)
            event = int(env.event(x))
            if event:
                break
        for offset in sorted({0, n}):
            if offset >= len(path):
                continue
            origin = path[offset - 1] if offset else env.s
            section = plane(g, origin)
            feat = features(g, origin, path[offset:], env.limit - offset, event)
            env.steps = offset
            env.wind[:offset] = 0
            winds = []
            for j in range(DRAWS):
                env.resample_future(base + ix * DRAWS + j)
                winds.append(env.wind.copy())
            winds = np.asarray(winds)
            xs = np.tile(origin, (DRAWS, 1))
            status = np.zeros(DRAWS, int)
            cross = np.full(DRAWS, section[2] is None, dtype=bool)
            for t in range(offset, env.limit):
                ids = np.flatnonzero(status == 0)
                if not len(ids):
                    break
                xs[ids] = env.predict_many(xs[ids], [f.action(g, x, t) for x in xs[ids]])
                xs[ids, 6:9] += winds[ids, t]
                for j in ids:
                    x = xs[j]
                    e = env.event(x)
                    if e > 0:
                        status[j] = 1
                    if e < 0:
                        status[j] = 2 if env.clearance(x) <= 0 else 3
                    if e >= 0 and passed(origin, x, section):
                        cross[j] = True
            records.append(
                dict(
                    scene=scene,
                    seed=seed,
                    task=task,
                    policy=i,
                    offset=offset,
                    features=json.dumps(feat, separators=(",", ":")),
                    success=int(sum(status == 1)),
                    post=int(sum(status == 2)),
                    other=int(sum((status == 0) | (status == 3))),
                    cross=int(sum(cross)),
                    draws=DRAWS,
                )
            )
    return records, env.calls


def collect(source, arm, out, workers):
    base = 34000000 if arm == "Pace" else 41000000
    work = [(i, k, base) for i, k in enumerate(jobs(source, arm))]
    with get_context("fork").Pool(workers) as pool:
        parts = pool.map(batch, work, chunksize=4)
    rows = [row for seq, cost in parts for row in seq]
    print(
        "tasks, candidates and calls",
        len(parts),
        len(rows),
        sum(cost for _, cost in parts),
        flush=True,
    )
    write(out, rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("arm", choices=("Pace", "R259"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    collect(args.source, args.arm, args.out, args.workers)
