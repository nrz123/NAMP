"""Audit R213 world-coordinate history, coarse signals, and paired flight outcomes."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from benchmarks.flight209 import save_table, summary
from benchmarks.flight210 import diagnose
from benchmarks.flight212 import channels, common_history, cutoffs, snapshot_summary
from experiments.flight213 import (
    ARMS,
    CAP,
    GROUPS,
    LIMIT,
    ROOT,
    SOURCE,
    TEST,
    config,
    tasks,
)
from experiments.hover180 import read
from experiments.hover181 import stream
from namp.training import _save
from scenarios.flight203 import TASKS, Flight

EPS = 1e-10


def training(root):
    rows = []
    banks = {}
    for group in GROUPS:
        start = snapshot_summary(SOURCE / group / "learned.json.gz")
        for arm in ARMS:
            folder = root / arm / group
            report = read(folder / "training.json.gz")
            end = snapshot_summary(folder / "learned.json.gz")
            assert report["original"] == start and report["end"] == end
            assert report["arm"] == arm and report["group"] == group
            assert report["limit"] == LIMIT and report["cap"] == CAP
            assert report["config"] == asdict(config(arm))
            assert report["limit_by_span"] and report["center_on_state"] == (arm == "centered")
            history = report["episodes"]
            assert [(e["seed"], e["task"]) for e in history] == tasks(group)
            assert not set(TEST).intersection(e["seed"] for e in history)
            costs = []
            updates = start["c_updates"]
            contexts = start["contexts"]
            visits = start["visits"]
            for i, rec in enumerate(history, 1):
                w = rec["window"]
                assert w["branch"] == start["branches"] + i
                updates += len(w["updates"])
                visits += 2 * len(w["pairs"])
                assert rec["updates"] == updates and rec["contexts"] >= contexts
                contexts = rec["contexts"]
                e = Flight(rec["seed"], rec["task"])
                n = len(w["steps"])
                for step in w["steps"]:
                    assert 3 <= len(step["paths"]) <= 3 + 3
                    assert not e.event(e.s)
                    assert np.allclose(
                        e.step(step["action"]), step["state"], atol=1e-10, rtol=0
                    )
                assert e.event(e.s) == rec["event"]
                for pair in w["pairs"]:
                    n += len(pair["alt"]["actions"])
                    n += sum(
                        len(z[k]["actions"]) for z in pair["repeats"] for k in ("main", "alt")
                    )
                assert len(rec["costs"]) == n
                costs.extend(rec["costs"])
            assert all(0 < a <= CAP and 0 < b <= LIMIT for a, b in costs)
            assert end["branches"] == start["branches"] + len(history)
            assert end["c_updates"] == updates and end["contexts"] == contexts
            assert abs(end["visits"] - visits) < 1e-8
            assert all(start[key] != end[key] for key in ("c_sha256", "tree_sha256"))
            banks["trials", arm, group] = end["state_sha256"]
            rows.append(
                dict(
                    arm=arm,
                    group=group,
                    episodes=len(history),
                    start_branch=start["branches"],
                    end_branch=end["branches"],
                    start_c=start["c_updates"],
                    end_c=end["c_updates"],
                    updates=updates - start["c_updates"],
                    start_visits=start["visits"],
                    end_visits=visits,
                    visits=visits - start["visits"],
                    plans=len(costs),
                    max_calls=max(n for n, t in costs),
                    max_cpu=max(t for n, t in costs),
                    calls=sum(n for n, t in costs),
                    cpu=sum(t for n, t in costs),
                    input_digest=start["state_sha256"],
                    output_digest=end["state_sha256"],
                )
            )
    save_table(root / "training.csv", rows)
    return banks


def pack(root, phase, group, arm):
    path = root / "records" / f"{phase}_{group}_{arm}.json.gz"
    if path.exists():
        return read(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [
        read(root / phase / arm / f"{c}_{t}.json.gz")
        for c in TEST
        if stream(c) == group
        for t in TASKS
    ]
    _save(path, data)
    assert read(path) == data
    return data


def geometry(step, arm):
    """Check all spans with integer comparisons, weighting roots once per visited layer."""
    counts = Counter(
        roots=0,
        centered=0,
        outside=0,
        outside_xyz=0,
        coarse_roots=0,
        checked_axes=0,
        root_only=0,
        root_only_outside=0,
        no_contact=0,
    )
    missed = False
    for path, contacts, logs in zip(
        step["paths"], step["contacts"], step["geometry"], strict=True
    ):
        prev = [0] * 12
        for i, (exp, contact, record) in enumerate(
            zip([[0] * 12, *path], contacts, logs, strict=True)
        ):
            center, outside, xyz, span = record
            assert len(span) == 12 and all(type(k) is int and k >= 0 for k in span)
            assert center in (0, 1) and 0 <= xyz <= outside <= 12
            if arm == "centered":
                assert center and not outside
            counts["roots"] += 1
            counts["centered"] += center
            counts["outside"] += int(outside > 0)
            counts["outside_xyz"] += xyz
            if i:
                counts["coarse_roots"] += 1
                for a, b, n in zip(prev, exp, logs[i - 1][3], strict=True):
                    if b > a:
                        assert 1 <= b - a <= 2 and n > 1 << (b - a)
                        counts["checked_axes"] += 1
                missed |= bool(contact[0] > 0 and contact[1] and xyz)
            prev = exp
    only = step["coarse"] and not step["fine"] and not step["moved"]
    counts["root_only"] = int(only)
    counts["root_only_outside"] = int(only and missed)
    counts["no_contact"] = int(not step["coarse"] and not step["fine"])
    return counts


def height_context(episode):
    """Classify the penultimate action on vertical exits, before the final drift."""
    log = episode["log"]
    last = log[-1]["state"]
    out = dict(
        pen_no_contact=0,
        pen_root=0,
        pen_moved=0,
        pen_fine=0,
        pen_exec_positive=0,
        pen_moved_positive=0,
        pen_inherited=0,
        pen_already_outward=0,
        pen_thrust_outward=0,
    )
    if abs(last[2]) < 1:
        return out
    side = np.sign(last[2])
    before = log[-3]["state"]
    s = log[-2]
    kind = (
        "fine"
        if s["fine"]
        else "moved"
        if s["moved"]
        else "root"
        if s["coarse"]
        else "no_contact"
    )
    out["pen_" + kind] = 1
    positive = s["executed_score"] > EPS and s["parts"][-1][3] > EPS
    out.update(
        pen_exec_positive=int(positive),
        pen_moved_positive=int(positive and kind == "moved"),
        pen_inherited=int(s["selected_source"] == "inherited"),
        pen_already_outward=int(side * before[2] > 0 and side * before[8] > 0),
        pen_thrust_outward=int(side * s["action"][0] > 1e-8),
    )
    return out


def early_control(base, variant):
    """Paired first observation. Later state distributions are policy dependent."""
    out = dict(seed=base["seed"], task=base["task"])
    for episode in (base, variant):
        s = episode["log"][0]
        arm = episode["arm"]
        metrics = channels(s, arm)
        out[arm + "_fine"] = int(s["fine"])
        out[arm + "_only"] = int(s["coarse"] and not s["fine"])
        for k in ("tagged", "tag_pos", "executed_tag_pos", "all_exec_tag_pos"):
            out[arm + "_" + k] = metrics[k]
    return out


def flights(root, banks):
    shared = []
    early = []
    lost = cutoffs(root)
    rows = []
    for group in GROUPS:
        files = [pack(root, "trials", group, a) for a in ARMS]
        pairs = [(c, t) for c in TEST if stream(c) == group for t in TASKS]
        for (c, t), bundle in zip(pairs, zip(*files, strict=True), strict=True):
            assert len({d["env"] for d in bundle}) == 1

            early.append(early_control(*bundle))
            shared.extend(common_history(bundle[0], d) for d in bundle[1:])
            for a, d in zip(ARMS, bundle, strict=True):
                row = summary("trials", c, t, a, d, banks)
                assert not row["over_steps"] and not row["repeat_increments"]
                row.update(diagnose(d))
                row.update(height_context(d))
                first = d["log"][0]["contacts"][0][0][0] > 0
                row.update(
                    initial_miss=int(not first),
                    cutoff=int((a, c, t) in lost),
                    timeout=int(d["event"] == 0),
                    upper=int(d["log"][-1]["state"][2] >= 1),
                    lower=int(d["log"][-1]["state"][2] <= -1),
                )
                row["strict"] = row["success"] * (1 - row["cutoff"])
                row["strict_z_min"] = row["z_exit"] * (1 - row["cutoff"])
                row["strict_z_max"] = row["strict_z_min"] + row["cutoff"]
                counts = Counter()
                for s in d["log"]:
                    counts.update(channels(s, a))
                    counts.update(geometry(s, a))
                row.update(dict(counts))
                rows.append(row)
            # A different chart can change even the initial fine chain.
            # Only compare the subset missing the goal in both initial chains.
            pair = rows[-len(ARMS) :]
            for r in pair:
                r["both_finished"] = int(not any(y["cutoff"] for y in pair))
                r["both_initial_miss"] = int(all(y["initial_miss"] for y in pair))
        del files
    assert len(rows) == len(TEST) * len(TASKS) * len(ARMS)
    assert sum(r["cutoff"] for r in rows) == len(lost)
    save_table(root / "initial.csv", early)
    save_table(root / "common.csv", shared)
    save_table(root / "flights.csv", rows)
    return rows


def aggregate(rows, group="all", task="all"):
    acc = []
    for arm in ARMS:
        sub = [
            r
            for r in rows
            if r["arm"] == arm and group in ("all", r["group"]) and task in ("all", r["task"])
        ]
        r = dict(arm=arm, group=group, task=task, flights=len(sub))
        for key in sub[0]:
            if key in ("seed", "event", "phase", "arm", "group", "task"):
                continue
            r[key] = (max if key.startswith("max_") else sum)(s[key] for s in sub)
        r.update(calls_step=r["calls"] / r["steps"], cpu_step=r["cpu"] / r["steps"])
        assert r["upper"] + r["lower"] == r["z_exit"]
        assert r["failed"] + r["timeout"] + r["success"] == r["flights"]
        assert (
            sum(
                r[k]
                for k in (
                    "no_tag",
                    "masked_only",
                    "cost_block",
                    "tag_block",
                    "score_block",
                    "tag_pos",
                )
            )
            == r["coarse_only"]
        )
        assert r["joint"] + r["new_on_exec"] == r["executed_tag_pos"]
        assert r["z_exit"] == sum(
            r["pen_" + k] for k in ("no_contact", "root", "moved", "fine")
        )
        assert r["root_only"] + r["moved_only"] == r["coarse_only"]
        assert r["no_contact"] + r["coarse_only"] + r["fine"] == r["steps"]
        assert r["coarse_roots"] == r["choices"]
        acc.append(r)
    return acc


def contrasts(rows):
    # The same resampled seeds for every treatment, task and numerator/denominator.
    rng = np.random.default_rng(213)
    samples = np.concatenate(
        [
            rng.choice([i for i, c in enumerate(TEST) if stream(c) == g], (20000, 16))
            for g in GROUPS
        ],
        axis=1,
    )
    result = []
    metrics = [
        (k, None)
        for k in (
            "strict",
            "success",
            "z_exit",
            "strict_z_min",
            "strict_z_max",
            "upper",
            "lower",
            "failed",
            "timeout",
            "xy_exit",
            "attitude_exit",
            "unsafe_choice",
            "unsafe_with_wind",
        )
    ]
    metrics += [
        (k, "steps")
        for k in (
            "fine",
            "no_contact",
            "root_only",
            "root_only_outside",
            "moved_only",
            "tagged",
            "all_tag",
            "all_tag_pos",
            "all_exec_tag_pos",
            "root_block",
            "lost_at_execution",
            "no_signal_at_execution",
            "coarse_only",
            "tag_pos",
            "executed_tag_pos",
            "calls",
            "cpu",
            "extra",
        )
    ]
    metrics += [
        (k, "coarse_only")
        for k in (
            "tagged",
            "tag_raw_pos",
            "tag_pos",
            "tag_pivotal",
            "tag_block",
            "any_pos",
            "executed_tag",
            "executed_tag_pos",
            "joint",
            "dropped",
            "dropped_zero",
        )
    ]
    metrics += [
        ("root_only", "coarse_only"),
        ("moved_tag_pos", "moved_only"),
        ("moved_exec_pos", "moved_only"),
        ("parent_flip", "positive"),
        ("negative_flip", "positive"),
        ("positive_hides_negative", "writes"),
        ("opposed", "from_parent"),
    ]
    # Conditional on the fixed set of seeds completing both first runs,
    # for sensitivity only. Primary comparisons keep all flights.
    for subset in ("all", "both_initial_miss", "both_finished"):
        series = {}
        for arm in ARMS:
            records = sorted(
                [r for r in rows if r["arm"] == arm], key=lambda r: (r["seed"], r["task"])
            )
            series[arm] = records
        keep = np.array([subset == "all" or r[subset] for r in series["fixed"]], dtype=bool)
        if not keep.any():
            continue

        def values(arm, key):
            if key is None:
                return keep.astype(float)
            return np.array([s[key] for s in series[arm]]) * keep

        def draws(x):
            return x.reshape(len(TEST), -1).sum(axis=1)[samples].sum(axis=1)

        for key, denom in metrics:
            if subset != "all" and key not in ("strict", "success", "z_exit"):
                continue
            x0, y0 = values("fixed", key), values("fixed", denom)
            dy0 = draws(y0)
            for a in ARMS[1:]:
                x, y = values(a, key), values(a, denom)
                if min(y.sum(), y0.sum()) == 0:
                    continue
                dy = draws(y)
                idx = (dy > 0) & (dy0 > 0)
                dist = draws(x)[idx] / dy[idx] - draws(x0)[idx] / dy0[idx]
                b = x0.sum() / y0.sum()
                v = x.sum() / y.sum()
                lo, hi = np.quantile(dist, [0.025, 0.975])
                result.append(
                    dict(
                        subset=subset,
                        arm=a,
                        metric=key,
                        per=denom or "flight",
                        baseline=b,
                        value=v,
                        delta=v - b,
                        lo=lo,
                        hi=hi,
                        gained=int((x > x0).sum()) if not denom else "",
                        lost=int((x < x0).sum()) if not denom else "",
                        draws=len(dist),
                    )
                )
    return result


def evaluate(root, banks):
    rows = flights(root, banks)
    totals = aggregate(rows)
    save_table(root / "totals.csv", totals)
    save_table(root / "groups.csv", [r for group in GROUPS for r in aggregate(rows, group)])
    save_table(root / "tasks.csv", [r for task in TASKS for r in aggregate(rows, task=task)])
    save_table(root / "paired.csv", contrasts(rows))
    for r in totals:
        print(
            r["arm"],
            r["flights"],
            r["strict"],
            r["success"],
            r["z_exit"],
            r["coarse_only"],
            r["tag_pos"],
            r["executed_tag_pos"],
            r["parent_flip"],
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="?", type=Path, default=ROOT)
    folder = ap.parse_args().folder
    evaluate(folder, training(folder))
