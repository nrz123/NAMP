"""R209. Frozen, matched closed loops with identical seeds, wind and planning limits."""

import argparse
import gc
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from experiments import flight209 as original
from experiments.flight197_run import measure
from experiments.flight207_shadow import PrivateNodes
from experiments.flight209 import CAP, CONFIG, GROUPS, LIMIT
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp import RegionPlanner
from namp.domain import Grid
from namp.training import _digest, _identity, _restore, _save, _summary
from scenarios.flight203 import TASKS, Flight

BANKS = {}


def load(root, arm, group, study=original):
    base = study.make(study.TEST.start, "near", arm, RegionPlanner)
    state = read(root / arm / group / "learned.json.gz")
    report = read(root / arm / group / "training.json.gz")
    assert len(report["episodes"]) == len(study.tasks(group))
    summary = _summary(state)
    assert report["episodes"][-1]["after"] == summary
    _restore(base, state, _identity(base))
    BANKS[arm, group] = base, summary["state_sha256"]


def flight(seed, task, arm, study=original):
    group = stream(seed)
    base, digest = BANKS[arm, group]
    p = study.make(seed, task, arm, RegionPlanner)
    assert _identity(p) == _identity(base) and p.c == CONFIG and not p.explore
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    e = p.boundary.env
    fingerprint = _digest([e.s, e.wind, e.goal, p.boundary.frame.origin, p.boundary.frame.h])
    caps = Grid(p.boundary.frame, Flight.state_domain).axes
    log = []
    while e.steps < e.limit and not e.event(e.s):
        d, r = measure(p, "post")
        assert 0 < r["calls"] <= CAP and 0 < r["cpu"] <= LIMIT
        merged = over = 0
        for path in r["paths"]:
            for exp in path:
                merged += sum(exp[i] >= n for i, n in caps.items())
                over += sum(exp[i] > n for i, n in caps.items())
        if arm == "bounded":
            assert over == 0
        fine = any(levels[0][0] > 0 for levels in r["contacts"])
        coarse = any(z[0] > 0 for levels in r["contacts"] for z in levels[1:])
        moved = any(z[0] > 0 and not z[1] for levels in r["contacts"] for z in levels[1:])
        extra = {} if study is original else study.trace(p, d, arm)
        p.execute(d)
        log.append(
            dict(
                cpu=r["cpu"],
                calls=r["calls"],
                fine=fine,
                coarse=coarse,
                moved=moved,
                merged=merged,
                over=over,
                paths=r["paths"],
                contacts=r["contacts"],
                action=d.action,
                state=e.s.copy(),
                **extra,
            )
        )
    assert sum(r["calls"] for r in log) == e.calls - e.steps
    return dict(
        seed=seed,
        group=group,
        task=task,
        arm=arm,
        checkpoint=digest,
        env=fingerprint,
        event=e.event(e.s),
        hits=p.metrics["restored_puct_context_hits"],
        limits=list(caps.values()),
        log=log,
    )


def pair(job, *, study_name=original.__name__):
    from importlib import import_module

    study = import_module(study_name)
    folder, seed, task = job
    path = folder / f"{seed}_{task}.json.gz"
    if path.exists():
        saved = read(path)
        assert all(
            saved[arm]["checkpoint"] == BANKS[arm, stream(seed)][1] for arm in study.ARMS
        )
        return
    gc.collect()
    order = (
        study.ARMS
        if ((seed - study.TEST.start) // 2 + list(TASKS).index(task)) % 2
        else study.ARMS[::-1]
    )
    result = {arm: flight(seed, task, arm, study) for arm in order}
    assert len({z["env"] for z in result.values()}) == 1
    _save(path, result)
    print(seed, task, *(result[arm]["event"] for arm in study.ARMS), flush=True)


def run(root, workers, groups=GROUPS, frozen=False, *, study=original):
    folder = root / ("frozen" if frozen else "trials")
    folder.mkdir(exist_ok=True, parents=True)
    for group in groups:
        if frozen:
            base = study.make(study.TEST.start, "near", study.ARMS[0], RegionPlanner)
            state = read(study.SOURCE / group / "learned.json.gz")
            _restore(base, state, _identity(base))
            digest = _digest(state)
            del state
            for arm in study.ARMS:
                BANKS[arm, group] = base, digest
            del base
        else:
            for arm in study.ARMS:
                load(root, arm, group, study)
        gc.collect()
        gc.freeze()
        try:
            gc.set_threshold(30000, 200, 200)
            jobs = [(folder, c, t) for c in study.TEST if stream(c) == group for t in TASKS]
            with get_context("fork").Pool(workers) as pool:
                list(pool.imap_unordered(partial(pair, study_name=study.__name__), jobs))
        finally:
            gc.unfreeze()
            BANKS.clear()
            gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    ap.add_argument(
        "--frozen", action="store_true", help="compare both rules from identical R208 snapshots"
    )
    a = ap.parse_args()
    preload()
    run(a.folder, a.workers, a.groups, a.frozen)
