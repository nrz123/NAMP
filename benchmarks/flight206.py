"""Re-integrate R206 training, closed-loop flights and isolated coarse motion probes."""

import argparse
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmarks import flight203_feedback as feedback
from benchmarks.flight197 import table
from benchmarks.flight204_cases import replay
from benchmarks.flight205 import bill
from benchmarks.flight206_paths import AXES, FIELDS, counters, trajectory
from benchmarks.flight206_probe import probe, synthetic
from experiments.flight206 import ROOT, TEST, TRAIN, protocol
from experiments.flight206_run import ARMS, CAPS, PRE, cap
from experiments.hover180 import read
from experiments.hover181 import stream
from namp.coordinates import FineFrame
from namp.training import _save
from scenarios.flight203 import TASKS, Flight

CONTRASTS = (
    *((f"restore{n}", f"base{n}") for n in CAPS),
    *(
        (f"{m}{i}", f"{m}{j}")
        for m in ("base", "restore")
        for i, j in [(8, 4), (12, 4), (12, 8)]
    ),
    ("base4", "fine"),
    ("restore4", "fine"),
    ("base12", "fine"),
    ("restore12", "fine"),
    ("base4", "pre_base4"),
    ("restore4", "pre_restore4"),
    ("pre_restore4", "pre_base4"),
)
METRICS = (
    "success",
    "unsafe",
    "timeout",
    "steps",
    "initial_strict",
    "progress4",
    "best_predicted",
    "upper_predicted",
    "lower_predicted",
    "best_reach",
    "best_depth",
    *(f"best_{axis}_{suffix}" for suffix in ("span", "reach") for axis in AXES),
    "continued",
    "beyond",
    "inferred_beyond",
    "at_cap",
    "inserted",
    "restored",
    "all_inserted",
    "all_restored",
    "calls",
    "cpu",
    "ms",
    "per_calls",
)


def weights():
    """Resample 32 seeds per stream, preserving tasks and all paired arms."""
    w = np.ones((10001, len(TEST)))
    rng = np.random.default_rng(206)
    for start in range(2):
        w[1:, start::2] = rng.multinomial(32, np.full(32, 1 / 32), size=len(w) - 1)
    return w


def block(spec):
    root, raw, c, keys = spec
    path = root / "trials" / f"{c}.json.gz"
    if raw:
        _save(path, {t: {a: read(raw / f"{c}_{t}_{a}.json.gz") for a in ARMS} for t in TASKS})
    data = read(path)
    assert set(data) == set(TASKS)
    rows = defaultdict(list)
    totals = defaultdict(counters)
    levels = defaultdict(Counter)
    for task in TASKS:
        group = data[task]
        assert set(group) == set(ARMS)
        old_cache, cache = {}, {}
        e = Flight(c, task)
        frame = FineFrame(*group["base4"]["frame"])
        fine = group["base4"]["initial"][0][0]
        assert group["pre_base4"]["initial"][0][0] == fine
        assert group["pre_base4"]["frame"] == group["base4"]["frame"]
        rows["singles"].extend(probe(e, frame, fine))
        costs = []
        for a in ARMS:
            f = group[a]
            assert (f["seed"], f["task"], f["arm"]) == (c, task, a)
            control = group["pre_base4" if a in PRE else "base4"]
            r, *_ = replay(Flight(c, task), f, control, keys[stream(c), a in PRE], old_cache)
            stats = trajectory(e, frame, f, cache, totals, levels)
            assert stats["best_state_span"] == r["best_span"]
            assert stats["restored"] == f["log"][0]["recoveries"]
            assert stats["inserted"] == f["log"][0]["insertions"]
            stats["blocked_chains"] = stats.pop("blocked", 0)
            for log in f["log"]:
                assert 0 <= log["insertions"] + log["recoveries"] <= cap(a) * log["credits"]
                assert "restore" in a or log["recoveries"] == 0
            r.update(stats)
            r.update(
                all_restored=sum(z["recoveries"] for z in f["log"]),
                all_inserted=sum(z["insertions"] for z in f["log"]),
                ms=1000 * r["cpu"] / r["steps"],
                per_calls=r["calls"] / r["steps"],
            )
            for key in ("state", "xyz", "axis"):
                r["longer_" + key] = int(
                    r["best_" + key + "_span"] > r["lower_" + key + "_span"]
                )
                r["farther_" + key] = int(r[key + "_excess"] > 1e-9)
            rows["flights"].append(r)
            costs.append(f["cost"])
        rows["audit_cost"].append(bill(c, task, costs))
    return rows, totals, levels


def isolated(rows):
    index = {(r["seed"], r["task"], r["case"], r["cap"]): r for r in rows}
    assert len(index) == len(rows)
    for (c, t, case, n), r in index.items():
        assert r["restored"] + r["inserted"] <= n
        assert (
            r["state_hops"]
            <= r["xyz_hops"]
            <= r["axis_hops"]
            <= r["attempts"]
            <= r["predicted"]
        )
        if r["alive"] and r["stay"]:
            s = index[c, t, "single", n]
            b = index[c, t, "stay", n]
            q = index[c, t, "recovered", n]
            assert b["predicted"] == 1 and b["stop"] == "dead"
            assert q["restored"] == 1 and q["predicted"] >= 2
            assert all(
                s[k] == q[k]
                for k in ("predicted", "stop", "modeled", "state_hops", "xyz_hops", "axis_hops")
            )
    for name, predicate in [
        ("all", lambda r: True),
        ("live", lambda r: r["alive"]),
        ("live_stay", lambda r: r["alive"] and r["stay"]),
        ("live_forward", lambda r: r["alive"] and r["axis_delta"] > 0),
    ]:
        for case in ("single", "stay", "recovered"):
            for n in CAPS:
                p = [r for r in rows if r["cap"] == n and r["case"] == case and predicate(r)]
                if not p:
                    continue
                yield dict(
                    cohort=name,
                    case=case,
                    cap=n,
                    n=len(p),
                    recursive=sum(r["predicted"] >= 2 for r in p),
                    modeled_two=sum(r["modeled"] >= 2 for r in p),
                    **{
                        stop: sum(r["stop"] == stop for r in p)
                        for stop in ("root", "failure", "goal", "outside", "depth", "dead")
                    },
                    **{
                        k: np.mean([r[k] for r in p])
                        for k in (
                            "predicted",
                            "modeled",
                            "attempts",
                            "state_hops",
                            "xyz_hops",
                            "axis_hops",
                            "state_steps",
                            "xyz_steps",
                            "axis_steps",
                            "axis_stride_m",
                            "axis_predicted_m",
                            "state_m",
                            "xyz_m",
                            "axis_m",
                        )
                    },
                    **{k + "_two": sum(r[k + "_hops"] >= 2 for r in p) for k in AXES},
                )


def accuracy(totals):
    for (arm, kind), q in totals.items():
        assert 0 <= q["state"] <= q["xyz"] <= q["axis"] <= q["attempts"]
        r = dict(arm=arm, source=kind, **{k: q[k] for k in FIELDS})
        for name in (
            *AXES,
            "xyz_radius",
            "xyz_error",
            "axis_error",
            "moving_hit",
            "forward_hit",
            "sign_hit",
        ):
            key = {
                "sign_hit": "moving",
                "moving_hit": "moving",
                "forward_hit": "forward_count",
            }.get(name, "attempts")
            r[name + "_mean"] = q[name] / q[key] if q[key] else ""
        yield r


def aggregate(rows, totals, levels):
    flights = rows.pop("flights")
    lookup = {(r["seed"], r["task"], r["arm"]): r for r in flights}
    assert len(lookup) == len(flights) == len(TEST) * len(TASKS) * len(ARMS)
    rows["synthetic"] = synthetic()
    rows["isolated"] = list(isolated(rows["singles"]))
    rows["accuracy"] = list(accuracy(totals))
    fields = sorted({k for x in levels.values() for k in x})
    for (a, j), q in levels.items():
        rows["depths"].append(dict(arm=a, level=j, **{k: q[k] for k in fields}))
    for r in flights:
        r["fine_miss"] = lookup[r["seed"], r["task"], "fine"]["miss"]
    fields = sorted({k for r in flights for k in r} - {"seed", "task", "arm", "action"})
    w = weights()
    for cohort, select in [
        ("all", lambda r: True),
        ("far", lambda r: TASKS[r["task"]] >= 3.6),
        ("fine_miss", lambda r: r["fine_miss"]),
        *((t, lambda r, t=t: r["task"] == t) for t in TASKS),
    ]:
        groups = {a: [r for r in flights if r["arm"] == a and select(r)] for a in ARMS}
        if not groups["fine"]:
            continue
        for a, g in groups.items():
            n = len(g)
            rows["summary"].append(
                dict(
                    cohort=cohort,
                    arm=a,
                    n=n,
                    wins=sum(r["success"] for r in g),
                    failures=sum(r["unsafe"] for r in g),
                    timeouts=sum(r["timeout"] for r in g),
                    restored_starts=sum(r.get("restored", 0) > 0 for r in g),
                    restored_flights=sum(r["all_restored"] > 0 for r in g),
                    attempts=sum(r["steps"] for r in g),
                    total_calls=sum(r["calls"] for r in g),
                    total_cpu=sum(r["cpu"] for r in g),
                    peak_calls=max(r["max_calls"] for r in g),
                    peak_cpu=max(r["max_cpu"] for r in g),
                    **{k: np.mean([r.get(k, 0) for r in g]) for k in fields},
                )
            )
        for a, b in CONTRASTS:
            left, right = groups[a], groups[b]
            keys = (
                METRICS
                if cohort in ("all", "far", "fine_miss")
                else ("success", "best_axis_reach", "best_xyz_reach")
            )
            marks = np.zeros((len(TEST), len(keys) + 1))
            plus = minus = change = 0
            for x, y in zip(left, right, strict=True):
                assert (x["seed"], x["task"]) == (y["seed"], y["task"])
                plus += x["success"] > y["success"]
                minus += x["success"] < y["success"]
                change += int(np.max(np.abs(np.subtract(x["action"], y["action"]))) > 1e-6)
                marks[x["seed"] - TEST.start] += [1] + [x.get(k, 0) - y.get(k, 0) for k in keys]
            est = w @ marks
            est = est[est[:, 0] > 0]
            delta = est[:, 1:] / est[:, 0:1]
            lo, hi = np.quantile(delta[1:], (0.025, 0.975), axis=0)
            for j, k in enumerate(keys):
                rows["paired"].append(
                    dict(
                        cohort=cohort,
                        left=a,
                        right=b,
                        n=len(left),
                        won=plus,
                        lost=minus,
                        action_changes=change,
                        metric=k,
                        difference=delta[0, j],
                        low=lo[j],
                        high=hi[j],
                    )
                )
    for r in flights:
        item = {k: r[k] for k in ("seed", "task", "arm")}
        item.update({k: r.get(k, 0) for k in fields})
        rows[f"flights_{(r['seed'] - TEST.start) // 16 + 1}"].append(item)


def verify_all(root, raw, workers):
    rows = defaultdict(list)
    totals = defaultdict(counters)
    levels = defaultdict(Counter)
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
        for part, count, extra in pool.imap(block, [(root, raw, c, keys) for c in TEST]):
            for name, seq in part.items():
                rows[name].extend(seq)
            for key, s in extra.items():
                levels[key].update(s)
            for key, s in count.items():
                totals[key].update(s)
    for k in ("training", "flights", "audit_cost"):
        print(
            k,
            len(rows[k]),
            "max",
            max(r["max_calls"] for r in rows[k]),
            max(r["max_cpu"] for r in rows[k]),
            flush=True,
        )
    aggregate(rows, totals, levels)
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
