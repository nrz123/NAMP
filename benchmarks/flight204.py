"""Rebuild or independently validate R204 archived trajectories and matched comparisons."""

import argparse
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks import flight203_feedback as feedback
from benchmarks.flight197 import table
from benchmarks.flight204_cases import block
from experiments.flight204 import ROOT, TEST, TRAIN, protocol
from experiments.flight204_run import ARMS
from scenarios.flight203 import TASKS


def subset(r, kind):
    if kind == "all":
        return True
    if kind == "long":
        return TASKS[r["task"]] >= 3.6
    if kind == "original":
        return r["task"] in ("near", "middle", "forward")
    if kind == "fine_miss":
        return r["fine_miss"]
    if kind == "blocked":
        return r["base_blocked"]
    return r["task"] == kind


def summary(rows):
    for arm in ARMS:
        flights = [r for r in rows if r["arm"] == arm]
        for kind in ("all", "original", "long", "fine_miss", "blocked", *TASKS):
            data = [r for r in flights if subset(r, kind)]
            if not data:
                continue
            item = dict(arm=arm, subset=kind, n=len(data))
            for key in (
                "success",
                "unsafe",
                "timeout",
                "steps",
                "passes",
                "expansions",
                "miss",
                "initial_strict",
                "extra",
                "strict",
                "blocked",
                "mixed_stop",
                "inferred",
                "uniform",
                "aac",
                "longer_one",
                "longer_span",
                "longer_reach",
            ):
                item[key] = sum(x[key] for x in data)
            for key in (
                "progress4",
                "first_fine_one",
                "first_best_one",
                "first_fine_span",
                "first_best_span",
                "fine_one",
                "upper_one",
                "best_one",
                "fine_span",
                "upper_span",
                "best_span",
                "fine_reach",
                "upper_reach",
                "best_reach",
                "fine_depth",
                "upper_depth",
                "best_depth",
            ):
                item[key] = np.mean([x[key] for x in data])
            n = sum(r["calls"] for r in data)
            ms = sum(r["cpu"] for r in data) * 1000
            yield dict(
                **item,
                calls_step=n / item["steps"],
                ms_step=ms / item["steps"],
                calls_flight=n / len(data),
                ms_flight=ms / len(data),
            )


def weights():
    # Keep each seed's seven tasks together. Resample independently inside A and B.
    w = np.ones((10001, len(TEST)))
    rng = np.random.default_rng(204)
    for indices in (np.arange(0, len(TEST), 2), np.arange(1, len(TEST), 2)):
        w[1:, indices] = rng.multinomial(
            len(indices), np.full(len(indices), 1 / len(indices)), size=len(w) - 1
        )
    return w


CONTRASTS = (
    ("base", "pre"),
    ("base", "fine"),
    ("root", "base"),
    ("mask", "base"),
    ("root_mask", "root"),
    ("root_mask", "base"),
    ("root_mask", "mask"),
    ("base", "plain"),
    ("root", "root_plain"),
    ("mask", "mask_plain"),
    ("root_mask", "root_mask_plain"),
    ("root_plain", "plain"),
    ("mask_plain", "plain"),
    ("root_mask_plain", "root_plain"),
    ("root_mask_plain", "mask_plain"),
    ("root_mask", "fine"),
    ("root", "fine"),
)


def paired(rows):
    w = weights()
    data = {(r["seed"], r["task"], r["arm"]): r for r in rows}
    keys = (
        "success",
        "unsafe",
        "best_one",
        "best_span",
        "best_reach",
        "initial_strict",
        "progress4",
        "calls",
        "cpu",
    )
    for a, b in CONTRASTS:
        for kind in ("all", "original", "long", "fine_miss", "blocked", *TASKS):
            mat = np.zeros((len(TEST), 4 + len(keys)))
            for i, c in enumerate(TEST):
                for task in TASKS:
                    x, y = data[c, task, a], data[c, task, b]
                    if not subset(x, kind):
                        continue
                    delta = x["success"] - y["success"]
                    changed = int(np.max(np.abs(np.subtract(x["action"], y["action"]))) > 1e-6)
                    mat[i] += [1, delta > 0, delta < 0, changed, *[x[k] - y[k] for k in keys]]
            z = w @ mat
            if not z[0, 0]:
                continue
            z = z[z[:, 0] > 0]
            n, win, loss, changed = map(int, z[0, :4])
            out = dict(
                left=a, right=b, subset=kind, n=n, win=win, loss=loss, first_changed=changed
            )
            diff = z[:, 4:] / z[:, :1]
            ci = np.quantile(diff[1:], (0.025, 0.975), axis=0)
            for j, key in enumerate(keys):
                out[key] = diff[0, j]
                out[key + "_lo"] = ci[0, j]
                out[key + "_hi"] = ci[1, j]
            yield out


def mechanism(totals):
    fields = sorted({key for s in totals.values() for key in s})
    for (arm, condition), z in totals.items():
        if not z["pairs"]:
            continue
        row = dict(arm=arm, condition=condition, **{k: z[k] for k in fields})
        row["compression"] = z["lower"] / z["exits"] if z["exits"] else ""
        row["matched_compression"] = (
            z["prefix_lower"] / z["prefix_jumps"] if z["prefix_jumps"] else ""
        )
        row["matched_duration"] = (
            z["equivalent"] / z["matched_edges"] if z["matched_edges"] else ""
        )
        yield row


def verify_all(root, raw, workers):
    rows = defaultdict(list)
    keys = {}
    with protocol(feedback), patch.object(feedback, "TEST", TEST):
        for g in TRAIN:
            probes, runs, pre, post = feedback.verify(root, g)
            rows["training"].extend(runs)
            rows["feedback"].extend(probes)
            keys[g, True] = pre
            keys[g, False] = post
    print("Training verified", len(rows["feedback"]), flush=True)
    if raw:
        (root / "trials").mkdir(exist_ok=True)
    totals = defaultdict(Counter)
    spans = defaultdict(Counter)
    with get_context("fork").Pool(workers) as pool:
        for part, count, extra in pool.imap(block, [(root, raw, c, keys) for c in TEST]):
            for name, seq in part.items():
                rows[name].extend(seq)
            for key, s in extra.items():
                spans[key].update(s)
            for key, s in count.items():
                totals[key].update(s)
    assert len(rows["flights"]) == len(ARMS) * len(TEST) * len(TASKS)
    lookup = {(r["seed"], r["task"], r["arm"]): r for r in rows["flights"]}
    for r in rows["flights"]:
        k = r["seed"], r["task"]
        r["fine_miss"] = lookup[k + ("fine",)]["miss"]
        r["base_blocked"] = lookup[k + ("base",)]["blocked"]
    rows["summary"] = list(summary(rows["flights"]))
    rows["paired"] = list(paired(rows["flights"]))
    rows["mechanism"] = list(mechanism(totals))
    fields = sorted({k for x in spans.values() for k in x})
    for (arm, level), x in spans.items():
        rows["depths"].append(
            dict(
                arm=arm,
                level=level,
                **{k: x[k] for k in fields},
                compression=x["lower"] / x["exits"] if x["exits"] else "",
                verified_ratio=x["verified_lower"] / x["verified_jumps"]
                if x["verified_jumps"]
                else "",
            )
        )
    assert len(rows["patterns"]) == totals["base", "fixed"]["aac"]
    for k in ("training", "flights", "audit_cost"):
        print(
            k,
            "max",
            max(r["max_calls"] for r in rows[k]),
            max(r["max_cpu"] for r in rows[k]),
            flush=True,
        )
    flights = rows.pop("flights")
    for row in flights:
        del row["action"]
        rows["flights_a" if row["seed"] % 2 else "flights_b"].append(row)
    for name, seq in rows.items():
        table(root / (name + ".csv"), seq, bool(raw))
        print(name, len(seq), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=7)
    a = parser.parse_args()
    verify_all(a.root, a.stage, a.workers)
