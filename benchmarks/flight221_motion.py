"""Offline full enumeration, independent of training and closed-loop budgets."""

import gc
import json
from collections import Counter
from statistics import median
from time import process_time

import numpy as np

from experiments.flight221 import ARMS, ROOT, make
from experiments.flight_training import Frozen
from namp.dynamics import TranslationCache
from namp.recursive import _center_handle, children
from scenarios.flight203 import Flight
from scenarios.flight221 import FlightMotion


def trial(seed, task, arm):
    p = make(seed, task, arm, Frozen)
    p._center_chart()
    p.regions.start_queries()
    b = p.boundary
    zero = (0,) * 12
    view = p.regions.view(zero)
    cells = list(children(zero, zero, (1,) * 12, p.regions.grid))
    handles = [_center_handle(b, i) for i in cells if view.anchor(i) is None]
    # Independent non-planning test. Enumerate the same fixed list even beyond
    # one decision's budget. Neither the controller nor its tree sees outputs.
    b.env = Flight(seed, task)
    stats = Counter()
    initial = b.env.calls
    result = []
    t0 = process_time()
    cache = (
        FlightMotion(b)
        if arm == "split"
        else (TranslationCache(b, (0, 1, 2)) if arm == "coarse" else None)
    )
    for source in handles:
        ids = (
            cache.predict(source, p.actions, stats)
            if cache
            else b.transition_batch([source], p.actions)
        )
        result.extend(ids)
    cpu = process_time() - t0
    b.prepare_points(result)
    events = np.array([b.event(i) for i in result])
    y = np.array([b._states[i] for i in result])
    points = np.array([b.point(i) for i in result])
    calls = b.env.calls - initial
    assert calls + stats["translated_predictions"] == len(result)
    row = dict(
        arm=arm,
        cells=len(cells),
        active=len(handles),
        pairs=len(result),
        calls=calls,
        cpu=cpu,
        success=int(sum(events == 1)),
        fail=int(sum(events == -1)),
        velocity=stats["velocity_hits"],
        rechecks=stats["velocity_rechecks"],
    )
    return row, (y, points, events)


def audit(seed, task, repeats):
    res = []
    ref = None
    for turn in range(repeats):
        for arm in ARMS[turn:] + ARMS[:turn]:
            gc.collect()
            row, sample = trial(seed, task, arm)
            if ref is None:
                ref = sample
            y, points, events = sample
            row.update(
                turn=turn,
                max_error=float(np.max(np.abs(y - ref[0]))),
                unequal_points=int(np.any(points != ref[1], axis=1).sum()),
                unequal_events=int((events != ref[2]).sum()),
            )
            assert (
                row["max_error"] < 1e-10
                and not row["unequal_points"]
                and not row["unequal_events"]
            )
            print(row, flush=True)
            res.append(row)
    return dict(
        seed=seed,
        task=task,
        rows=res,
        median_cpu={arm: median(r["cpu"] for r in res if r["arm"] == arm) for arm in ARMS},
    )


if __name__ == "__main__":
    results = [audit(220204, "reverse", 3), audit(220201, "near", 1)]
    (ROOT / "motion.json").write_text(json.dumps(results, indent=2))
