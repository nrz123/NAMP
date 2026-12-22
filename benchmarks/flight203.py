"""R203. Validate archives and paired estimates, or assemble a fresh run with --stage."""

import argparse
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from benchmarks.flight197 import table
from benchmarks.flight203_cases import feasible, verify
from benchmarks.flight203_feedback import verify as training
from benchmarks.flight203_pairs import replay, retest
from experiments.flight197_run import flags
from experiments.flight203 import ROOT
from experiments.flight203_feasible import TEST, TRAIN
from experiments.flight203_pairs import sample
from experiments.flight203_run import ARMS
from experiments.hover180 import read
from experiments.hover181 import stream
from namp.training import _save
from scenarios.flight203 import TASKS

MATCHED = ("pre", "post")
SHIFTS = ("still", "cross", "reverse")


def load(raw, c, t, arm):
    f = read(raw / f"{c}_{t}_{arm}.json.gz")
    if arm in MATCHED and any(flags(r)["extra"] for r in f["log"]):
        f["paired"] = read(raw / f"{c}_{t}_{arm}_pairs.json.gz")
    return f


def block(spec):
    root, raw, c, digests = spec
    path = root / "trials" / f"{c}.json.gz"
    if raw:
        out = {t: {a: load(raw, c, t, a) for a in ARMS} for t in TASKS}
        _save(path, out)
    data = read(path)
    assert set(data) == set(TASKS)
    rows = defaultdict(list)
    strict = {}
    for t in TASKS:
        rows["feasibility"].append(feasible(c, t))
        cases = data[t]
        assert set(cases) == set(ARMS)
        base = cases["post"]
        fine = cases["fine"]["log"]
        for arm in ARMS:
            f = cases[arm]
            row, states = verify(c, t, arm, f, base, digests[stream(c), arm == "pre"])
            row["fine_start_missed"] = int(not flags(fine[0])["fine"])
            row["fine_never"] = int(not any(flags(x)["fine"] for x in fine))
            row["first_changed"] = int(
                np.max(np.abs(np.subtract(fine[0]["action"], f["log"][0]["action"]))) > 1e-6
            )
            rows["flights"].append(row)
            bills = [f["cost"]]
            if arm in MATCHED:
                strict[arm, c, t] = [i for i, r in enumerate(f["log"]) if flags(r)["strict"]]
                hits, menus, more = replay(
                    f, f.get("paired", dict(records=[], costs=[])), states
                )
                rows["contacts"].extend(hits)
                rows["menus"].extend(menus)
                bills.extend(more)
                for hit in f.get("paired", {}).get("records", []):
                    if hit["step"] == 0 and arm == "post":
                        for key in (
                            "action",
                            "v",
                            "q",
                            "calls",
                            "contacts",
                            "centers",
                            "exact",
                        ):
                            assert hit["effects"]["fine"][key] == fine[0][key]
            rows["audit_cost"].append(
                dict(
                    seed=c,
                    task=t,
                    arm=arm,
                    decisions=len(bills),
                    calls=sum(x[0] for x in bills),
                    cpu=sum(x[1] for x in bills),
                    max_calls=max(x[0] for x in bills),
                    max_cpu=max(x[1] for x in bills),
                )
            )
    return rows, strict


def subset(r, label):
    if label == "all":
        return True
    if label == "shift":
        return r["task"] in SHIFTS
    if label in ("fine_start_missed", "fine_never"):
        return bool(r[label])
    if label in ("a", "b"):
        return r["group"] == label
    return r["task"] == label


def summary(rows):
    for arm in ARMS:
        for label in ("all", *TASKS, "shift", "fine_start_missed", "fine_never", "a", "b"):
            group = [r for r in rows if r["arm"] == arm and subset(r, label)]

            def total(k):
                return sum(r[k] for r in group)

            n = len(group)
            if not n:
                continue
            counts = {
                k: total(k)
                for k in (
                    "success",
                    "unsafe",
                    "timeout",
                    "steps",
                    "passes",
                    "expansions",
                    "initial_miss",
                    "initial_strict",
                    "miss",
                    "lead",
                    "later_fine",
                    "extra",
                    "strict",
                    "first_positive_q",
                    "first_zero_q",
                    "first_changed",
                    "rescue2",
                    "rescue4",
                    "rescue6",
                    "fine_exists",
                    "upper_exists",
                    "axis_expanded",
                    "upper_nearer",
                    "rescue8",
                    "rescue12",
                )
            }
            yield dict(
                arm=arm,
                subset=label,
                n=n,
                **counts,
                **{
                    k: total(k) / n
                    for k in (
                        "fine_closest",
                        "upper_closest",
                        "progress4",
                        "min_gap",
                        "first_fine",
                        "first_wind",
                        "last_wind",
                        "best_wind",
                    )
                },
                calls_step=total("calls") / total("steps"),
                ms_step=1e3 * total("cpu") / total("steps"),
                calls_flight=total("calls") / n,
                ms_flight=1e3 * total("cpu") / n,
            )


def weights():
    w = np.ones((10001, len(TEST)))
    rng = np.random.default_rng(203)
    for ix in (np.arange(0, len(TEST), 2), np.arange(1, len(TEST), 2)):
        w[1:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=len(w) - 1)
    return w


def paired(rows):
    w = weights()
    lookup = {(r["seed"], r["task"], r["arm"]): r for r in rows}
    for a, b in (
        ("post", "fine"),
        ("k1", "fine"),
        ("consecutive", "fine"),
        ("pre", "fine"),
        ("post", "pre"),
        ("k1", "post"),
        ("consecutive", "post"),
    ):
        for label in ("all", *TASKS, "shift", "fine_start_missed", "fine_never"):
            mat = np.zeros((len(TEST), 6))
            for j, c in enumerate(TEST):
                for task in TASKS:
                    x, y = lookup[c, task, a], lookup[c, task, b]
                    if not subset(x, label):
                        continue
                    delta = x["success"] - y["success"]
                    mat[j] += [
                        1,
                        delta > 0,
                        delta < 0,
                        x["calls"] - y["calls"],
                        1000 * (x["cpu"] - y["cpu"]),
                        x["best_wind"] - y["best_wind"],
                    ]
            z = w @ mat
            if z[0, 0] == 0:
                continue
            z = z[z[:, 0] > 0]
            n, win, loss = map(int, z[0, :3])
            out = dict(
                left=a,
                right=b,
                subset=label,
                n=n,
                win=win,
                loss=loss,
                p_paired=binomtest(win, win + loss).pvalue if win + loss else 1.0,
            )
            for name, values in (
                ("pp", 100 * (z[:, 1] - z[:, 2])),
                ("calls", z[:, 3]),
                ("ms", z[:, 4]),
                ("prefix", z[:, 5]),
            ):
                v = values / z[:, 0]
                out[name] = v[0]
                out[name + "_low"], out[name + "_high"] = np.quantile(v[1:], [0.025, 0.975])
            # Only single-task tests have one independent matched pair per seed.
            if label not in TASKS:
                out["p_paired"] = ""
            yield out


def effects(rows):
    for arm in MATCHED:
        for t in ("all", *TASKS, "shift"):
            for label in ("extra", "strict", "exclusive"):
                group = [
                    r
                    for r in rows
                    if r["arm"] == arm and subset(r, t) and (label == "extra" or r[label])
                ]
                if not group:
                    continue
                keys = [
                    "fits",
                    "path_success",
                    "still_success",
                    "path_exact",
                    "rescue",
                    "actual",
                ]
                keys.extend(
                    a + "_" + k
                    for a in ("zero", "off", "fine")
                    for k in ("q_changed", "change", "better", "worse", "win", "loss")
                )
                yield dict(
                    arm=arm,
                    subset=t,
                    filter=label,
                    decisions=len(group),
                    flights=len({(r["seed"], r["task"]) for r in group}),
                    **{k: sum(r[k] for r in group) for k in keys},
                )


def verify_all(root, raw, workers):
    rows = defaultdict(list)
    digests = {}
    for g in TRAIN:
        probes, runs, pre, post = training(root, g)
        rows["training"].extend(runs)
        rows["feedback"].extend(probes)
        digests[g, True] = pre
        digests[g, False] = post
    print("Training verified", len(rows["feedback"]), flush=True)
    if raw:
        (root / "trials").mkdir(exist_ok=True)
    strict = {}
    with get_context("fork").Pool(workers) as pool:
        for part, indices in pool.imap(block, [(root, raw, c, digests) for c in TEST]):
            for key, items in part.items():
                rows[key].extend(items)
            strict.update(indices)
    for arm in MATCHED:
        expected = sample({(c, t): v for (m, c, t), v in strict.items() if m == arm})
        assert expected == {
            (r["seed"], r["task"], r["step"] - 1) for r in rows["menus"] if r["arm"] == arm
        }
    rows["retest"], cost = retest(root)
    rows["audit_cost"].append(cost)
    rows["summary"] = list(summary(rows["flights"]))
    rows["paired"] = list(paired(rows["flights"]))
    rows["effects"] = list(effects(rows["contacts"]))
    for key, seq in rows.items():
        table(root / (key + ".csv"), seq, bool(raw))
        print(key, len(seq), flush=True)
    for k in ("training", "flights", "audit_cost"):
        print(
            k, "max", max(r["max_calls"] for r in rows[k]), max(r["max_cpu"] for r in rows[k])
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    verify_all(args.root, args.stage, args.workers)
