"""Audit R209 checkpoints, packs, budgets and paired seed-level outcomes."""

import argparse
import csv
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.flight209 import ARMS, CAP, CONFIG, GROUPS, LIMIT, ROOT, SOURCE, TEST, tasks
from experiments.hover180 import read
from experiments.hover181 import stream
from namp.training import _save, _summary
from scenarios.flight197 import HEADINGS
from scenarios.flight203 import TASKS, Flight

PHASES = ("frozen", "trials")


def save_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        w = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def training(root, *, source=SOURCE, arms=ARMS, schedule=tasks, test=TEST):
    checkpoints = {}
    rows = []
    for group in GROUPS:
        start = _summary(read(source / group / "learned.json.gz"))
        for arm in arms:
            folder = root / arm / group
            data = read(folder / "training.json.gz")
            end = _summary(read(folder / "learned.json.gz"))
            assert data["original"] == start
            assert data["arm"] == arm and data["group"] == group
            assert data["config"] == asdict(CONFIG)
            assert data["limit"] == LIMIT and data["cap"] == CAP
            eps = data["episodes"]
            assert [(e["seed"], e["task"]) for e in eps] == schedule(group)
            assert not set(test).intersection(e["seed"] for e in eps)
            before = start
            for record in eps:
                after, window = record["after"], record["window"]
                assert after["branches"] == window["branch"] == before["branches"] + 1
                assert after["c_updates"] - before["c_updates"] == len(window["updates"])
                assert np.isclose(
                    after["visits"] - before["visits"],
                    2 * len(window["pairs"]),
                    atol=1e-8,
                    rtol=0.0,
                )
                assert after["contexts"] >= before["contexts"]
                before = after
            assert before == end
            assert (
                start["c_sha256"] != end["c_sha256"]
                and start["tree_sha256"] != end["tree_sha256"]
            )
            costs = [pair for e in eps for pair in e["costs"]]
            assert all(0 < a <= CAP and 0 < b <= LIMIT for a, b in costs)
            rows.append(
                dict(
                    arm=arm,
                    group=group,
                    episodes=len(eps),
                    start_branch=start["branches"],
                    end_branch=end["branches"],
                    start_c=start["c_updates"],
                    end_c=end["c_updates"],
                    updates=end["c_updates"] - start["c_updates"],
                    start_visits=start["visits"],
                    end_visits=end["visits"],
                    visits=end["visits"] - start["visits"],
                    contexts=end["contexts"] - start["contexts"],
                    plans=len(costs),
                    max_calls=max(a for a, b in costs),
                    max_cpu=max(b for a, b in costs),
                    calls=sum(a for a, b in costs),
                    cpu=sum(b for a, b in costs),
                    input_digest=start["state_sha256"],
                    output_digest=end["state_sha256"],
                )
            )
            checkpoints["frozen", arm, group] = start["state_sha256"]
            checkpoints["trials", arm, group] = end["state_sha256"]
    save_table(root / "training.csv", rows)
    return checkpoints


def pack(root, phase, task, test=TEST):
    path = root / "records" / f"{phase}_{task}.json.gz"
    if path.exists():
        return read(path)
    path.parent.mkdir(exist_ok=True)
    data = [read(root / phase / f"{c}_{task}.json.gz") for c in test]
    _save(path, data)
    assert read(path) == data
    return data


def summary(phase, c, t, arm, data, banks):
    assert (data["seed"], data["task"], data["arm"], data["group"]) == (c, t, arm, stream(c))
    assert data["checkpoint"] == banks[phase, arm, stream(c)]
    log = data["log"]
    assert log and len(log) <= 16
    assert data["event"] in (-1, 0, 1)
    if not data["event"]:
        assert len(log) == 16
    totals = Counter()
    gx, gy = HEADINGS[(c // 2) % 4] * TASKS[t]
    for j, step in enumerate(log):
        assert 0 < step["calls"] <= CAP and 0 < step["cpu"] <= LIMIT
        assert np.isfinite(step["action"]).all() and np.isfinite(step["state"]).all()
        x, y, z, r, p, w = step["state"][:6]
        xy_exit = x * x + y * y >= Flight.boundary_radius**2
        z_exit = abs(z) >= 1
        tilt_exit = r * r + p * p >= 0.75**2 or abs(w) >= 1
        goal = (x - gx) ** 2 + (y - gy) ** 2 + z * z <= Flight.radius**2
        expected = -1 if xy_exit or z_exit or tilt_exit else int(goal)
        assert expected == (data["event"] if j == len(log) - 1 else 0)
        levels = [v for part in step["contacts"] for v in part[1:]]
        assert step["fine"] == any(part[0][0] > 0 for part in step["contacts"])
        assert step["coarse"] == any(v[0] > 0 for v in levels)
        assert step["moved"] == any(v[0] > 0 and not v[1] for v in levels)
        limits = data["limits"]
        overshoot = 0
        assert len(step["paths"]) == len(step["contacts"])
        for path, contacts in zip(step["paths"], step["contacts"], strict=True):
            assert len(contacts) == 1 + len(path) <= CONFIG.max_scales
            source = [0] * 12
            for exp in path:
                assert (
                    len(exp) == 12
                    and all(a <= b <= CONFIG.max_exp for a, b in zip(source, exp))
                    and source != exp
                )
                totals["choices"] += 1
                totals["locked_choices"] += any(
                    source[i] >= n and source[i] < CONFIG.max_exp for i, n in enumerate(limits)
                )
                overshoot += sum(exp[i] > n for i, n in enumerate(limits))
                totals["repeat_increments"] += sum(
                    exp[i] > source[i] >= n for i, n in enumerate(limits)
                )
                source = exp
        assert overshoot == step["over"]
        if arm == "bounded":
            assert not overshoot and not totals["repeat_increments"]
        totals["any_merge"] += int(step["merged"] > 0)
        totals["over"] += int(overshoot > 0)
        totals["fine"] += step["fine"]
        totals["coarse_only"] += step["coarse"] and not step["fine"]
        totals["moved_only"] += step["moved"] and not step["fine"]
    return dict(
        phase=phase,
        seed=c,
        group=stream(c),
        task=t,
        arm=arm,
        event=data["event"],
        steps=len(log),
        success=int(data["event"] == 1),
        failed=int(data["event"] == -1),
        xy_exit=int(xy_exit),
        z_exit=int(z_exit),
        attitude_exit=int(tilt_exit),
        first_fine=int(log[0]["fine"]),
        first_coarse_only=int(log[0]["coarse"] and not log[0]["fine"]),
        first_moved_only=int(log[0]["moved"] and not log[0]["fine"]),
        reached=int(totals["fine"] + totals["coarse_only"] > 0),
        fine=totals["fine"],
        coarse_only=totals["coarse_only"],
        moved_only=totals["moved_only"],
        calls=sum(s["calls"] for s in log),
        cpu=sum(s["cpu"] for s in log),
        max_calls=max(s["calls"] for s in log),
        max_cpu=max(s["cpu"] for s in log),
        choices=totals["choices"],
        locked_choices=totals["locked_choices"],
        repeat_increments=totals["repeat_increments"],
        over_steps=totals["over"],
        merge_steps=totals["any_merge"],
        restored_hits=data["hits"],
    )


def interval(delta):
    # Resample paired seeds within each continued stream. All tasks of a
    # seed use the same draw. Intervals condition on those two streams.
    rng = np.random.default_rng(209)
    v = np.asarray(delta).reshape(len(TEST), -1).mean(axis=1)
    vectors = [
        rng.choice(v[i::2], (20000, len(TEST) // 2), replace=True).mean(axis=1)
        for i in range(2)
    ]
    return np.quantile((vectors[0] + vectors[1]) / 2, [0.025, 0.975])


def paired(rows, phase, task):
    sel = [x for x in rows if x["phase"] == phase and (task == "all" or x["task"] == task)]
    sets = [[x for x in sel if x["arm"] == arm] for arm in ARMS]
    baseline, current = sets
    delta = []
    for a, b in zip(baseline, current, strict=True):
        assert (a["seed"], a["task"]) == (b["seed"], b["task"])
        delta.append(b["success"] - a["success"])
    low, high = interval(delta)
    result = dict(
        phase=phase,
        task=task,
        n=len(delta),
        wins=delta.count(1),
        losses=delta.count(-1),
        delta_pp=100 * mean(delta),
        lower_pp=100 * low,
        upper_pp=100 * high,
    )
    for arm, group in zip(ARMS, sets):

        def total(k):
            return sum(x[k] for x in group)

        for k in (
            "success",
            "failed",
            "xy_exit",
            "z_exit",
            "attitude_exit",
            "first_fine",
            "first_coarse_only",
            "first_moved_only",
            "steps",
            "reached",
            "fine",
            "coarse_only",
            "moved_only",
            "calls",
            "cpu",
            "choices",
            "locked_choices",
            "repeat_increments",
            "over_steps",
            "merge_steps",
            "restored_hits",
        ):
            result[arm + "_" + k] = total(k)
        result[arm + "_ms"] = 1000 * total("cpu") / total("steps")
        result[arm + "_calls_step"] = total("calls") / total("steps")
    return result


def verify(root):
    banks = training(root)
    rows = []
    for phase in PHASES:
        archive = {t: pack(root, phase, t) for t in TASKS}
        for i, c in enumerate(TEST):
            for t in TASKS:
                pair = archive[t][i]
                assert pair["overlap"]["env"] == pair["bounded"]["env"]
                for arm in ARMS:
                    rows.append(summary(phase, c, t, arm, pair[arm], banks))
    save_table(root / "flights.csv", rows)
    output = [paired(rows, phase, t) for phase in PHASES for t in ("all", *TASKS)]
    save_table(root / "paired.csv", output)
    for r in output:
        if r["task"] == "all":
            print(r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="?", type=Path, default=ROOT)
    verify(ap.parse_args().folder)
