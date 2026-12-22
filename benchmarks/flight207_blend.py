"""Audit the masked proposal before stalled-policy escape, on the full rollout state."""

import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmarks.flight197 import table
from benchmarks.flight207_cases import bill, effect, outcome, replay
from benchmarks.flight207_distance import identifier, read
from benchmarks.flight207_selection import changed, observe
from benchmarks.flight207_stats import interval, ratio, weights
from experiments.flight200_pairs import alternative
from experiments.flight207 import ROOT
from experiments.flight207_run import clean, planner, prepare
from experiments.flight207_shadow import copies, shadow
from experiments.hover180 import read as load
from namp.training import _save
from scenarios.flight203 import Flight


@copies()
def check(job):
    root, c, t, i = job
    clean()
    p, digest = planner(root, c, t, "full")
    bank = load(root / "trials" / f"{c}.json.gz")[t]
    assert bank["full"]["checkpoint"] == digest
    bills = []
    for j in range(i + 1):
        ref = bank["full"]["log"][j]
        if i == j:
            q = shadow(p)
            _, z = observe(q, "zero", bank["pairs"][i]["probes"]["zero"], bills)
            action = z["blended"]
            assert changed(action, z["final"]) and not z["anchors"]
            successor = q.boundary._states[q.root_predictions[action]]
        d, a = observe(p, "full", ref, bills)
        if i != j:
            p.execute(d)
            np.testing.assert_equal(p.boundary.env.s, ref["state"])
    assert a["blended"] == a["final"] and a["anchors"]
    alt = alternative(p, action, successor)
    return dict(seed=c, task=t, step=i, action=action, branch=alt, plans=bills)


def review(root, run, workers):
    selection = read(root, "selection")
    group = [r for r in selection if r["group"] == "coarse"]
    assert not any(
        int(r[k]) for r in group for k in ("full_escape", "full_check", "zero_check")
    )
    todo = [
        (root, int(r["seed"]), r["task"], int(r["step"]))
        for r in group
        if int(r["zero_escape"])
    ]
    path = root / "blend.json.gz"
    if run:
        prepare(root, ["full"])
        with get_context("fork").Pool(workers) as pool:
            _save(path, pool.map(check, todo, chunksize=1))
    data = load(path)
    assert [(root, r["seed"], r["task"], r["step"]) for r in data] == todo
    selected = {tuple(map(str, identifier(r))): r for r in data}
    comparisons = {
        identifier(x): x
        for i in range(1, 9)
        for x in read(root, f"comparisons_{i}")
        if x["group"] == "coarse" and x["control"] == "zero"
    }
    assert len(comparisons) == len(group)
    rows = []
    fees = []
    fields = (
        "command",
        "safe4",
        "faster",
        "slower",
        "closer",
        "farther",
        "better",
        "worse",
        "win",
        "loss",
        "avoided",
        "caused",
    )
    for s in group:
        key = identifier(s)
        c, t, i = int(s["seed"]), s["task"], int(s["step"])
        x = comparisons[key]
        if key in selected:
            v = selected[key]
            bank = load(root / "trials" / f"{c}.json.gz")[t]
            f = bank["full"]
            log = f["log"]
            zero = bank["pairs"][i]["probes"]["zero"]
            e = Flight(c, t)
            states = [e.s.copy()] + [np.asarray(r["state"]) for r in log]
            u = outcome(e, i, states[i:], f["event"])
            bills = list(v["plans"])
            assert [k[0] for k in bills] == [r["calls"] for r in log[:i]] + [
                zero["calls"],
                log[i]["calls"],
            ]
            alt = replay(e, states[i], i, v["action"], v["branch"], bills)
            if v["action"] == log[i]["action"]:
                assert u == alt
            fees.append(dict(step=i, **bill(c, t, "pre_escape", bills)))
            x = effect(log[i], dict(zero, action=v["action"]), u, alt)
        assert int(x["command"]) == int(s["blend_diff"])
        rows.append(
            dict(
                seed=c,
                task=t,
                step=i,
                replayed=int(key in selected),
                **{k: int(x[k]) for k in fields},
            )
        )
    table(root / "blend.csv", rows, run)
    table(root / "blend_cost.csv", fees, run)
    z = interval(
        weights(),
        rows,
        lambda r: [1, r["win"] - r["loss"], r["closer"], r["closer"] + r["farther"]],
    )
    print("Pre-escape checks", len(rows), len(fees), max(r["max_cpu"] for r in fees))
    for k in (0, 1, None):
        print(
            k, {f: sum(r[f] for r in rows if k is None or k == r["replayed"]) for f in fields}
        )
    print(
        "Success delta and conditional progress wins",
        ratio(z[:, 1], z[:, 0]),
        ratio(z[:, 2], z[:, 3]),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    review(a.root, a.run, a.workers)
