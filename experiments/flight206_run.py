"""R206. Compare the ordinary and recovery rules on identical frozen flight checkpoints."""

import argparse
import gc
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import copy
from dataclasses import replace
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments import flight199_run as audit
from experiments import flight204_run as prior
from experiments.flight197 import setup
from experiments.flight200_pairs import shadow
from experiments.flight201_run import observed
from experiments.flight203 import Limited
from experiments.flight206 import ROOT, TEST, TRAIN, imported, training_tasks
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp import abstraction
from namp import planner as engine
from namp.diffusion import diffuse
from namp.graph import event_of
from namp.training import _digest, _identity, _restore, _save
from scenarios.flight203 import TASKS

CAPS = (4, 8, 12)
PRE = ("pre_base4", "pre_restore4")
POST = ("fine", *(f"{m}{b}" for b in CAPS for m in ("base", "restore")))
ARMS = PRE + POST


def cap(arm):
    return (
        int(arm.removeprefix("pre_").removeprefix("base").removeprefix("restore"))
        if arm != "fine"
        else 0
    )


def motion(row):
    return any(event_of(k) is None and any(k[1]) and v > 0 for (k, _), v in row.prob.items())


def recovery_row(p, g, point, selected):
    """Filter out the recipient, terminal sources and donors without an ordinary move."""
    donors = [
        i
        for i, x in enumerate(g.points)
        if x != point and g.regions.anchor(x) is None and motion(g.rows[i][selected[i]])
    ]
    if not donors:
        return None
    local = SimpleNamespace(
        points=[g.points[i] for i in donors], rows=[g.rows[i] for i in donors], n=g.n
    )
    row = abstraction._interpolate(p, local, point, [selected[i] for i in donors])
    return row if motion(row) else None


def recover(p, lower, exp):
    """Reserve one budget slot per new point or restored point, in arrival-mass order."""
    assert p.engine == "direct" and p.direct_interpolation and p.c.independent_interp
    p.direct_interpolation = False
    try:
        g = abstraction.abstract_model(p, lower, exp)
    finally:
        p.direct_interpolation = True
    g.restored = []
    for _ in range(p.c.interp_budget):
        z = diffuse(p, g)
        choices = Counter(
            {k[1]: w for k, w in z["events"].items() if k[0] == "unknown" and w > 0}
        )
        # Only previously expanded all-DEAD direct groups qualify. Source points
        # at the horizon, pure terminal rows and mixed candidate groups are unchanged.
        for layer in z["paths"]:
            for i in layer:
                if g.groups[i] and g.dead(i) and g.regions.anchor(g.points[i]) is None:
                    choices[g.points[i]] = z["arrivals"][i]
        for target, _mass in choices.most_common():
            i = g.point_ix.get(target)
            if i is None:
                row = abstraction._interpolate(p, g, target, z["selected"])
            else:
                row = recovery_row(p, g, target, z["selected"])
                if row is None:
                    continue
            abstraction.apply_support(p.c, [row])
            points, groups, rows = g.points.copy(), g.groups.copy(), g.rows.copy()
            if i is None:
                points.append(target)
                groups.append([])
                rows.append([row])
                p.metrics["interpolated_points_built"] += 1
                p.metrics["abstract_rows_built"] += 1
            else:
                assert g.dead(i) and g.groups[i] and row.inferred
                g.restored.append(target)
                rows[i] = [row]
                p.metrics["restored_points"] += 1
            g.patch(p, groups, rows, points)
            p.attach_values(g)
            break
        else:
            break
    return g


def intervention(arm):
    return (
        patch.object(engine, "abstract_model", recover) if "restore" in arm else nullcontext()
    )


@lru_cache(maxsize=4)
def frozen(root, group, parent):
    if parent:
        state, digest = imported(group)
    else:
        bank = root / group
        log = read(bank / "training.json.gz")
        assert [(z["seed"], z["task"]) for z in log["episodes"]] == training_tasks(group)
        state = read(bank / "learned.json.gz")
        digest = log["episodes"][-1]["info"]["after"]
    assert _digest(state) == digest["state_sha256"]
    p = setup(Limited(TEST.start, "near"))
    _restore(p, state, _identity(p))
    return p, digest["state_sha256"]


def planner(root, c, t, arm):
    assert arm in ARMS
    base, digest = frozen(root, stream(c), arm in PRE)
    p = setup(Limited(c, t), fine=arm == "fine")
    p.c = replace(p.c, interp_budget=cap(arm)) if arm != "fine" else p.c
    p.rule = "center"
    p.exclude = False
    assert _identity(p) == _identity(base) and not p.explore
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = {key: copy(node) for key, node in base.tree.items()}
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    return p, digest


def capture(p):
    records = []

    class Trace(audit.Trace):
        def pack(self, g, z):
            initial = list(getattr(g, "restored", []))
            outside = [
                point for group, point in zip(g.groups, g.points, strict=True) if not group
            ]
            assert len(outside) + len(initial) <= p.c.interp_budget
            for point in initial:
                i = g.point_ix[point]
                assert g.groups[i] and g.regions.anchor(point) is None
                assert len(g.rows[i]) == 1 and g.rows[i][0].inferred and motion(g.rows[i][0])
            records.append(dict(restored=initial, inserted=outside))
            return super().pack(g, z)

    with patch.object(audit, "Trace", Trace):
        r, levels = prior.capture(p)
    for x, record in zip((u for row in levels for u in row), records, strict=True):
        x.update(record)
    return r, levels


def flight(root, c, t, arm):
    p, digest = planner(root, c, t, arm)
    e = p.boundary.env
    twin = shadow(p)
    log = []
    with intervention(arm):
        while not e.event(e.s) and e.steps < e.limit:
            m = p.metrics.copy()
            d, r = observed(p)
            delta = p.metrics - m
            p.execute(d)
            log.append(
                dict(
                    **r,
                    state=e.s.copy(),
                    insertions=delta["interpolated_points_built"],
                    recoveries=delta["restored_points"],
                )
            )
            assert log[-1]["insertions"] + log[-1]["recoveries"] <= cap(arm) * r["credits"]
        r, levels = capture(twin)
    for k in ("q", "v", "action", "calls", "contacts", "paths"):
        np.testing.assert_equal(r[k], log[0][k])
    frame = p.boundary.frame
    return dict(
        seed=c,
        task=t,
        arm=arm,
        checkpoint=digest,
        frame=[frame.h, frame.origin],
        log=log,
        event=e.event(e.s),
        initial=levels,
        cost=[r["calls"], r["cpu"]],
    )


_counter = 0


def job(spec):
    global _counter
    folder, root, c, t, arm = spec
    path = folder / f"{c}_{t}_{arm}.json.gz"
    if path.exists():
        return
    # Collect cycles from prior episodes before they can interrupt a later plan.
    if _counter % 6 == 0:
        gc.collect()
    _counter += 1
    gc.set_threshold(30000, 200, 200)
    f = flight(root, c, t, arm)
    _save(path, f)
    print(
        c, t, arm, f["event"], len(f["log"]), sum(r["recoveries"] for r in f["log"]), flush=True
    )


def run(folder, root, arms, workers, groups):
    folder.mkdir(exist_ok=True, parents=True)
    preload()
    for arm in arms:
        for g in groups:
            frozen(root, g, arm in PRE)
    jobs = [
        (folder, root, c, t, m)
        for c in TEST
        if stream(c) in groups
        for i, t in enumerate(TASKS)
        for m in np.roll(arms, (c + i) % len(arms)).tolist()
    ]
    gc.collect()
    gc.freeze()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        list(pool.map(job, jobs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--groups", nargs="+", choices=TRAIN, default=list(TRAIN))
    a = ap.parse_args()
    run(a.folder, a.root, a.arms, a.workers, a.groups)
