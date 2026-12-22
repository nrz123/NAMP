"""Frozen closed loops, paired by start and wind. First-state replay is timed separately."""

import argparse
from copy import copy
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight197 import DISTANCES, Limited, setup
from experiments.flight197_run import measure
from experiments.flight199_run import capture, frozen
from experiments.flight200_pairs import shadow
from experiments.flight201 import ARMS, LIMITS, ROOT, TEST, source, stopping
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp.training import _identity, _save

PRE = ARMS
POST = tuple("trained_" + m for m in LIMITS)
ALL = PRE + POST


def bank(root, c, arm):
    group = stream(c)
    if arm in PRE:
        return source(group)
    return root / arm.removeprefix("trained_") / group / "learned.json.gz"


def planner(root, c, k, arm):
    base, digest = frozen(bank(root, c, arm))
    p = setup(Limited(c, DISTANCES[k]), fine=arm == "fine")
    assert _identity(p) == _identity(base) and not p.explore
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = {key: copy(node) for key, node in base.tree.items()}
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    return p, digest


def observed(p):
    # Snapshot before the first backup on every pass. Do the bulk of
    # serialization after the measured controller call.
    seen = []

    def record(levels, g, phase):
        if phase == "begin" and g is levels[-1]:
            cache = {h: z for (h, _), z in p.chain_cache.items()}
            seen.append([cache[h]["anchors"] for h in levels])

    p.observe_backup = record
    prev = p.metrics.copy()
    try:
        d, r = measure(p, "post")
    finally:
        del p.observe_backup
    delta = p.metrics - prev
    points = {v: k for k, v in p.anchor_ids.items()}

    def point(token):
        if isinstance(token, tuple):
            assert token[0] == "region"
            return token[1]
        return points[token]

    r.update(
        hits=[[sorted(set(map(point, x))) for x in row] for row in seen],
        stops=delta["anchor_stops"],
        fine_stops=delta["fine_stops"],
        credits=len(d.credits),
        nodes=[u["nodes"] for u in d.passes],
        sources=delta["batch_queries"] // 17,
    )
    assert delta["batch_queries"] % 17 == 0
    assert len(d.passes) == len(seen) == delta["complete_iterations"]
    return d, r


def flight(root, c, k, arm):
    p, digest = planner(root, c, k, arm)
    e = p.boundary.env
    audit = shadow(p)
    log = []
    mode = arm.removeprefix("trained_")
    with stopping(mode):
        while not e.event(e.s) and e.steps < e.limit:
            d, r = observed(p)
            p.execute(d)
            log.append(dict(**r, state=e.s.copy()))
        d, r, parts = capture(audit, "post", all_passes=True)
        for key in ("q", "action", "v", "calls", "contacts", "paths"):
            np.testing.assert_equal(r[key], log[0][key])
        assert list(d.action) == list(log[0]["action"])
    frame = p.boundary.frame
    return dict(
        seed=c,
        k=k,
        arm=arm,
        checkpoint=digest,
        frame=[frame.h, frame.origin],
        log=log,
        event=e.event(e.s),
        initial=parts,
        cost=[r["calls"], r["cpu"]],
    )


def job(spec):
    folder, root, c, k, arm = spec
    path = folder / f"{c}_{k}_{arm}.json.gz"
    if path.exists():
        return
    data = flight(root, c, k, arm)
    _save(path, data)
    print(c, k, arm, data["event"], len(data["log"]), flush=True)


def run(folder, root, arms, workers, seeds=TEST):
    folder.mkdir(exist_ok=True, parents=True)
    preload()
    for arm in arms:
        for c in TEST[:2]:
            frozen(bank(root, c, arm))
    jobs = [
        (folder, root, c, k, m)
        for c in seeds
        for k in range(3)
        for m in np.roll(arms, (c + k) % len(arms)).tolist()
    ]
    with get_context("fork").Pool(workers) as pool:
        list(pool.imap_unordered(job, jobs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--phase", choices=["pre", "post", "all"], default="all")
    args = ap.parse_args()
    for phase, arms in (("pre", PRE), ("post", POST)):
        if args.phase in (phase, "all"):
            run(args.folder, args.root, arms, args.workers)
