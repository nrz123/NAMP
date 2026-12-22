"""Re-integrate all R207 outcomes, recompute paired statistics, and verify saved tables."""

import argparse
import time
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

from benchmarks import flight203_feedback as feedback
from benchmarks import flight207_menu as menu
from benchmarks import flight207_stats as stats
from benchmarks.flight197 import table
from benchmarks.flight207_cases import audit, flight
from experiments.flight207 import ROOT, TEST, TRAIN, protocol
from experiments.flight207_menu import sample
from experiments.flight207_run import ARMS
from experiments.hover180 import read
from experiments.hover181 import stream
from namp.training import _save
from scenarios.flight203 import TASKS

FIELDS = (*ARMS, "pairs")


def ready(path, wait):
    while wait and not path.is_file():
        time.sleep(3)
    return read(path)


def block(spec):
    root, raw, c, keys, wait = spec
    path = root / "trials" / f"{c}.json.gz"
    if raw:
        _save(
            path,
            {t: {a: ready(raw / f"{c}_{t}_{a}.json.gz", wait) for a in FIELDS} for t in TASKS},
        )
    data = read(path)
    assert set(TASKS) == set(data)
    rows = defaultdict(list)
    for t in TASKS:
        bank = data[t]
        assert set(bank) == set(FIELDS)
        fine = bank["fine"]
        hit = any(x[0][0] > 0 for x in fine["log"][0]["contacts"])
        for x, y in zip(fine["log"], bank["pre_fine"]["log"], strict=True):
            assert all(x[k] == y[k] for k in x if k != "cpu")
        for a in ARMS:
            assert bank[a]["frame"] == fine["frame"]
            r, states = flight(c, t, a, bank[a], keys)
            r.update(
                initial_hit=int(hit),
                ms=1000 * r["cpu"] / r["steps"],
                per_calls=r["calls"] / r["steps"],
            )
            rows["flights"].append(r)
            if a == "full":
                clocks, match, bill = audit(c, t, bank, states)
                assert clocks[0]["probe_hit"] == int(hit)
                rows["timing"].extend(clocks)
                rows["comparisons"].extend(match)
                rows["audit_cost"].append(bill)
    return c, rows


def verify_menus(root, raw, wait, rows):
    labels = defaultdict(list)
    for r in rows["timing"]:
        labels[r["seed"], r["task"]].append(r["group"])
    chosen = sample(labels)
    print("Selected", len(chosen), flush=True)
    for g in TRAIN:
        indices = sorted(x for x in chosen if stream(x[0]) == g)
        path = root / g / "menus.json.gz"
        if raw:
            _save(
                path, [ready(raw / f"{c}_{t}_{i}_menu.json.gz", wait) for c, t, i, _ in indices]
            )
        data = read(path)
        case = None
        for key, z in zip(indices, data, strict=True):
            assert tuple(z[k] for k in ("seed", "task", "step", "group")) == key
            c, t, i, k = key
            if c != case:
                trials = read(root / "trials" / f"{c}.json.gz")
                case = c
            a, b, cost = menu.verify(trials[t], z)
            rows["actions"].extend(a)
            rows["winds"].extend(b)
            rows["audit_cost"].append(cost)


def save(root, rows, key, write):
    table(root / (key + ".csv"), rows[key], write)
    print(key, len(rows[key]), flush=True)


def verify_all(root, raw, workers, wait=False):
    assert not wait or raw
    rows = defaultdict(list)
    keys = {}
    with protocol(feedback):
        for g in TRAIN:
            probes, runs, pre, post = feedback.verify(root, g)
            rows["training"].extend(runs)
            rows["feedback"].extend(probes)
            keys[g, True] = pre
            keys[g, False] = post
    print("Training verified", len(rows["feedback"]), flush=True)
    if raw:
        (root / "trials").mkdir(exist_ok=True)
    with get_context("fork").Pool(workers) as pool:
        for c, part in pool.imap(block, [(root, raw, c, keys, wait) for c in TEST]):
            for k, seq in part.items():
                rows[k].extend(seq)
            if raw:
                print("verified", c, flush=True)
    w = stats.weights()
    stats.summaries(rows, w)
    stats.effects(rows, w)
    stats.handover(rows, w)
    for k in (
        "training",
        "feedback",
        "summary",
        "paired",
        "effects",
        "handover",
        "switch",
        "timing",
    ):
        save(root, rows, k, bool(raw))
    for k, n in (("flights", 32), ("comparisons", 8)):
        for r in rows[k]:
            rows[k + "_" + str((r["seed"] - TEST.start) // n + 1)].append(r)
        for i in range(len(TEST) // n):
            save(root, rows, k + "_" + str(i + 1), bool(raw))
    verify_menus(root, raw, wait, rows)
    stats.menus(rows, w)
    for k in ("audit_cost", "actions", "winds", "accuracy", "retest"):
        save(root, rows, k, bool(raw))
    for k in ("training", "flights", "audit_cost"):
        print(
            k,
            "peak",
            max(r["max_calls"] for r in rows[k]),
            max(r["max_cpu"] for r in rows[k]),
            flush=True,
        )
    print(
        "All checks passed",
        len(rows["flights"]),
        len(rows["timing"]),
        len(rows["comparisons"]),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--stage", type=Path)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--wait",
        action="store_true",
        help="Wait for each atomic raw shard during a concurrent run",
    )
    a = ap.parse_args()
    verify_all(a.root, a.stage, a.workers, a.wait)
