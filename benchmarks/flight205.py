"""Re-integrate R205 physical outcomes, matched projections and intervention logs."""

import argparse
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks import flight203_feedback as feedback
from benchmarks import flight204 as previous
from benchmarks.flight197 import table
from benchmarks.flight204_cases import replay
from benchmarks.flight204_span import depths
from benchmarks.flight205_paths import (
    check_fixed,
    check_lock,
    counterfactual,
    delta,
    released,
    tag,
)
from experiments import flight203
from experiments.flight197 import setup
from experiments.flight203 import Limited
from experiments.flight205 import ROOT, TEST, TRAIN, protocol
from experiments.flight205_fixed import FIXED, HISTORY, examples
from experiments.flight205_run import ARMS, PRE
from experiments.hover180 import read
from experiments.hover181 import stream
from namp.coordinates import FineFrame
from namp.training import _save
from scenarios.flight203 import TASKS, Flight

CONTRASTS = (
    ("guard", "root"),
    ("guard", "base"),
    ("guard", "fine"),
    ("guard_mask", "root_mask"),
    ("guard_mask", "guard"),
    ("root", "base"),
    ("base", "fine"),
    ("root_mask", "root"),
    ("pre_guard", "pre_root"),
    ("pre_guard", "pre_base"),
    ("base", "pre_base"),
    ("guard", "pre_guard"),
    ("root", "pre_root"),
)


def weights():
    w = np.ones((10001, len(TEST)))
    rng = np.random.default_rng(205)
    for indices in (np.arange(0, len(TEST), 2), np.arange(1, len(TEST), 2)):
        w[1:, indices] = rng.multinomial(
            len(indices), np.full(len(indices), 1 / len(indices)), size=len(w) - 1
        )
    return w


def bill(seed, task, items):
    return dict(
        seed=seed,
        task=task,
        decisions=len(items),
        calls=sum(x[0] for x in items),
        cpu=sum(x[1] for x in items),
        max_calls=max(x[0] for x in items),
        max_cpu=max(x[1] for x in items),
    )


def fixed(e, frame, data, key, rows, totals, spans, cache, old=None):
    domain = "old" if old else "fixed"
    assert set(data) == set(HISTORY if old else FIXED)
    parts, detail, times = check_fixed(e, frame, data, key, cache, old)
    if detail:
        rows["patterns"].append(detail)
    rows["durations"].extend(times)
    for arm, q in parts.items():
        totals[arm, domain].update(q)
        for _, s in depths(e, frame, data[arm]["levels"], cache):
            spans[arm, domain].update(s)
        if parts["root_mask"].get("matched_failure", 0):
            totals[arm, domain + "_blocked_c"].update(q)
    return [x["cost"] for x in data.values()]


def block(spec):
    root, raw, c, keys = spec
    path = root / "trials" / f"{c}.json.gz"
    if raw:
        _save(
            path,
            {
                t: {a: read(raw / f"{c}_{t}_{a}.json.gz") for a in (*ARMS, "fixed")}
                for t in TASKS
            },
        )
    data = read(path)
    assert set(data) == set(TASKS)
    rows = defaultdict(list)
    totals = defaultdict(Counter)
    spans = defaultdict(Counter)
    for task in TASKS:
        group = data[task]
        assert set(group) == set((*ARMS, "fixed"))
        cache = {}
        e = Flight(c, task)
        frame = FineFrame(*group["base"]["frame"])
        assert (
            group["fixed"]["root"]["levels"][0]
            == group["pre_base"]["initial"][0][0]
            == group["base"]["initial"][0][0]
        )
        assert group["pre_base"]["frame"] == group["base"]["frame"]
        bills = fixed(
            e, frame, group["fixed"], keys[stream(c), True], rows, totals, spans, cache
        )
        lock = check_lock(e, frame, group["root"], group["guard"], cache)
        lr = group["root"]["locked"]["observation"]
        bills.append((lr["calls"], lr["cpu"]))
        for arm in ARMS:
            f = group[arm]
            assert (f["seed"], f["task"], f["arm"]) == (c, task, arm)
            control = group["pre_base" if arm in PRE else "base"]
            row, total, uniform, by_depth = replay(
                Flight(c, task),
                dict(f, arm=tag(arm)),
                control,
                keys[stream(c), arm in PRE],
                cache,
            )
            row["arm"] = arm
            passed = Counter()
            for levels in f["initial"]:
                passed.update(released(e, frame, levels, arm, cache))
            total.update(passed)
            if arm == "root":
                for metric in ("one", "span", "reach"):
                    lock["ref_" + metric] = row["best_" + metric]
                lock["ref_strict"] = row["initial_strict"]
            for j, stats in by_depth.items():
                spans[arm, str(j)].update(stats)
            totals[arm, "adaptive"].update(total)
            totals[arm, "uniform"].update(uniform)
            bills.append(f["cost"])
            row["changed_from_root"] = int(
                delta(
                    f["log"][0]["action"],
                    group["pre_root" if arm in PRE else "root"]["log"][0]["action"],
                )
                > 1e-6
            )
            for k in (
                "through",
                "consecutive",
                "verified",
                "verified_more",
                "more",
                "consecutive_verified",
                "via_goal",
            ):
                row[k] = int(passed[k] > 0)
            zero = counterfactual(f)
            if zero:
                rows["credit"].append(dict(**zero, via_opened=row["via_goal"]))
                bills.append((f["zero"]["calls"], f["zero"]["cpu"]))
            rows["flights"].append(row)
        rows["locked"].append(lock)
        rows["audit_cost"].append(bill(c, task, bills))
    return rows, totals, spans


def aggregate(rows, totals, spans):
    lookup = {(r["seed"], r["task"], r["arm"]): r for r in rows["flights"]}
    assert len(lookup) == len(rows["flights"]) == len(ARMS) * len(TEST) * len(TASKS)
    for r in rows["flights"]:
        c, t = r["seed"], r["task"]
        r["fine_miss"] = lookup[c, t, "fine"]["miss"]
        r["base_blocked"] = lookup[c, t, "base"]["blocked"]
    with patch.multiple(previous, ARMS=ARMS, CONTRASTS=CONTRASTS, TEST=TEST, weights=weights):
        rows["summary"] = list(previous.summary(rows["flights"]))
        rows["paired"] = list(previous.paired(rows["flights"]))
    rows["mechanism"] = list(previous.mechanism(totals))
    fields = sorted({k for x in spans.values() for k in x})
    for (arm, level), x in spans.items():
        rows["depths"].append(dict(arm=arm, level=level, **{k: x[k] for k in fields}))
    for r in rows["flights"]:
        del r["action"]
        rows["flights_a" if r["seed"] % 2 else "flights_b"].append(r)
    for a in ARMS:
        flights = [r for r in rows["flights"] if r["arm"] == a]
        x = [r for r in rows["credit"] if r["arm"] == a]
        assert len(x) == sum(r["initial_strict"] for r in flights)
        fields = (
            "through",
            "consecutive",
            "verified",
            "more",
            "verified_more",
            "consecutive_verified",
            "via_goal",
        )
        rows["propagation"].append(
            dict(
                arm=a,
                n=len(flights),
                **{k: sum(r[k] for r in flights) for k in fields},
                strict=len(x),
                value_changes=sum(r["v_change"] > 1e-9 for r in x),
                q_changes=sum(r["q_change"] > 1e-9 for r in x),
                action_changes=sum(r["action_change"] > 1e-6 for r in x),
                through_strict=sum(r["via_opened"] for r in x),
                through_changed=sum(r["via_opened"] and r["action_change"] > 1e-6 for r in x),
                path_changes=sum(r["path_change"] for r in x),
            )
        )


def history(root, raw, rows, totals, spans):
    index = examples()
    parents = {
        g: read(flight203.ROOT / g / "training.json.gz")["episodes"][-1]["info"]["after"][
            "state_sha256"
        ]
        for g in TRAIN
    }
    path = root / "historical.json.gz"
    if raw:
        _save(path, [read(raw / f"{c}_{t}_fixed.json.gz") for c, t in index])
    for (c, t), d in zip(index, read(path), strict=True):
        frame = setup(Limited(c, t)).boundary.frame
        bills = fixed(
            Flight(c, t), frame, d, parents[stream(c)], rows, totals, spans, {}, index[c, t]
        )
        rows["audit_cost"].append(bill(c, t, bills))
    assert totals["root_mask", "old"]["matched_failure"] == 70


def verify_all(root, raw, workers):
    rows = defaultdict(list)
    totals = defaultdict(Counter)
    spans = defaultdict(Counter)
    keys = {}
    with protocol(feedback):
        for g in TRAIN:
            probes, runs, pre, post = feedback.verify(root, g)
            rows["training"].extend(runs)
            rows["feedback"].extend(probes)
            keys[g, True] = pre
            keys[g, False] = post
    print("Training verified", len(rows["feedback"]), flush=True)
    history(root, raw, rows, totals, spans)
    if raw:
        (root / "trials").mkdir(exist_ok=True)
    with get_context("fork").Pool(workers) as pool:
        for part, count, extra in pool.imap(block, [(root, raw, c, keys) for c in TEST]):
            for name, seq in part.items():
                rows[name].extend(seq)
            for key, s in extra.items():
                spans[key].update(s)
            for key, s in count.items():
                totals[key].update(s)
    aggregate(rows, totals, spans)
    for k in ("training", "flights", "audit_cost"):
        print(
            k,
            "max",
            max(r["max_calls"] for r in rows[k]),
            max(r["max_cpu"] for r in rows[k]),
            flush=True,
        )
    del rows["flights"]
    for k, seq in rows.items():
        table(root / (k + ".csv"), seq, bool(raw))
        print(k, len(seq), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--stage", type=Path)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    verify_all(a.root, a.stage, a.workers)
