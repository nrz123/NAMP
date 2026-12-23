"""Paired R219.1 and R220 full planning. No parameter updates or retries."""

import argparse
import gc
import json
from collections import Counter
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np

from benchmarks.flight219_geometry import check
from experiments import flight218, flight220
from experiments.flight207_shadow import PrivateNodes
from experiments.flight_training import CAP, LIMIT, Frozen
from experiments.hover181 import decide, stream
from experiments.hover181_warm import preload
from namp.training import _identity
from scenarios.flight203 import TASKS


def branch(seed, task, arm, base):
    p = flight220.make(seed, task, arm, cls=Frozen)
    assert _identity(p) == _identity(base) and not p.explore
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.successful_directions = [x.copy() for x in base.successful_directions]
    p.branch = base.branch + 1
    return p


def advance(p):
    e = p.boundary.env
    before = p.metrics.copy()
    e.begin()
    cold = p.start_cost if not e.steps else 0
    _, d, _, stop, cpu, _ = decide(e, p, None, None, LIMIT - cold)
    calls = e.calls - e.steps - e.start_calls
    assert 0 <= calls <= CAP
    row = dict(step=e.steps + 1, calls=calls, cpu=cpu + cold, stop=stop)
    if stop:
        return row, None
    assert cpu + cold <= LIMIT
    delta = p.metrics - before
    assert all(max(r["nodes"]) <= p.c.budget_cap for r in d.passes)
    row.update(
        action=d.action,
        hits=delta["translated_predictions"],
        levels=max(len(r["path"]) for r in d.passes),
        leaves=delta["geometry_leaves"],
        values=[r["after"] for r in d.passes],
        nodes=[r["nodes"] for r in d.passes],
    )
    p.execute(d)
    return row, d.passes


def run(seed, task, index, base, info, reuse):
    arms = ("off", reuse)
    planners = {arm: branch(seed, task, arm, base) for arm in arms}
    records = {arm: [] for arm in arms}
    paired = 0
    for step in range(planners["off"].boundary.env.limit):
        outputs = {}
        for arm in arms if (index + step) % 2 == 0 else arms[::-1]:
            p = planners[arm]
            e = p.boundary.env
            rows = records[arm]
            if e.event(e.s) or (rows and rows[-1]["stop"]):
                continue
            row, passes = advance(p)
            rows.append(row)
            if passes is not None:
                outputs[arm] = (row, passes)
        if len(outputs) == 2:
            a, b = outputs["off"], outputs[reuse]
            assert a[0]["action"] == b[0]["action"] and a[1] == b[1], (seed, task, step)
            assert a[0]["calls"] == b[0]["calls"] + b[0]["hits"]
            assert a[0]["hits"] == 0
            np.testing.assert_array_equal(
                planners["off"].boundary.env.s, planners[reuse].boundary.env.s
            )
            paired += 1
        if not outputs:
            break
    result = dict(seed=seed, task=task, source=info["state_sha256"], paired=paired)
    for arm, p in planners.items():
        assert not p.C.updates
        env = p.boundary.env
        event = int(env.event(env.s))
        stop = records[arm][-1]["stop"]
        outcome = stop or {1: "success", -1: "boundary", 0: "timeout"}[event]
        result[arm] = dict(outcome=outcome, steps=records[arm])
    return result


def summary(records, reuse):
    arms = ("off", reuse)

    def describe(pairs):
        out = dict(n=len(pairs))
        for i, arm in enumerate(arms):
            rows = [pair[i] for pair in pairs]
            out[arm] = dict(
                calls=sum(t["calls"] for t in rows), cpu=sum(t["cpu"] for t in rows)
            )
        if pairs:
            out.update(
                saved_calls_fraction=1 - out[reuse]["calls"] / out["off"]["calls"],
                saved_cpu_fraction=1 - out[reuse]["cpu"] / out["off"]["cpu"],
                median_ms_change=1000 * median(y["cpu"] - x["cpu"] for x, y in pairs),
            )
        return out

    pairs = [
        (r["off"]["steps"][i], r[reuse]["steps"][i])
        for r in records
        for i in range(r["paired"])
    ]
    totals = {}
    for arm in arms:
        attempts = [s for r in records for s in r[arm]["steps"]]
        totals[arm] = dict(
            attempts=len(attempts),
            outcomes=Counter(r[arm]["outcome"] for r in records),
            calls=sum(t["calls"] for t in attempts),
            cpu=sum(t["cpu"] for t in attempts),
        )
    return dict(
        cases=len(records),
        control_axes=flight220.AXES["off"],
        reuse_axes=flight220.AXES[reuse],
        call_budget=CAP,
        cpu_budget=LIMIT,
        including_interrupted=totals,
        paired=describe(pairs),
        with_coarse=describe([p for p in pairs if p[0]["levels"]]),
        fine_only=describe([p for p in pairs if not p[0]["levels"]]),
        with_hits=sum(y["hits"] > 0 for x, y in pairs),
    )


def geometry(reuse):
    arms = ("off", reuse)
    report = {}
    for arm in arms:
        start = process_time()
        r = check(translation_axes=flight220.AXES[arm], translation_scope=flight220.scope(arm))
        report[arm] = dict(cpu_including_checks=process_time() - start, **r)
    a, b = report["off"], report[reuse]
    assert a["levels"][-1]["calls"] - b["levels"][-1]["calls"] == b["translated"]

    def structural(d):
        return {
            k: v
            for k, v in d.items()
            if k not in ("calls", "cpu_including_checks", "translated", "levels")
        }

    assert structural(a) == structural(b)
    assert list(map(structural, a["levels"])) == list(map(structural, b["levels"]))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--reuse", choices=("xyz", "coarse", "xy"), default="coarse")
    args = ap.parse_args()
    reuse = args.reuse
    out = args.folder
    out.mkdir(parents=True, exist_ok=True)
    gc.disable()
    preload()
    records = []
    with (out / "pairs.jsonl").open("x") as f:
        for seed in (218203, 218208):
            base, info = flight218.study.load(flight220.SOURCE / stream(seed), "A")
            for task in TASKS:
                gc.collect()
                pair = run(seed, task, len(records), base, info, reuse)
                print(json.dumps(pair), file=f, flush=True)
                records.append(pair)
                print(
                    seed,
                    task,
                    pair["paired"],
                    pair["off"]["outcome"],
                    pair[reuse]["outcome"],
                    flush=True,
                )
            del base
            gc.collect()
    for name, obj in (("summary", summary(records, reuse)), ("geometry", geometry(reuse))):
        (out / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n")


if __name__ == "__main__":
    main()
