"""Audit R212 signed propagation, paired trajectories and C/PUCT continuations."""

import argparse
import csv
import gc
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from benchmarks.flight209 import save_table, summary
from benchmarks.flight210 import diagnose
from experiments.flight212 import (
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
from namp.training import _save, _summary
from scenarios.flight203 import TASKS, Flight

EPS = 1e-10


def snapshot_summary(path):
    # JSON arrays in one archived tree are acyclic. Avoid a full GC scan of
    # millions of immutable numbers during the offline digest check.
    enabled = gc.isenabled()
    gc.disable()
    try:
        return _summary(read(path))
    finally:
        if enabled:
            gc.enable()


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
        assert banks["trials", "scalar", group] == banks["trials", "split", group]
        a, b = [read(root / x / group / "training.json.gz")["episodes"] for x in ARMS[:2]]
        for x, y in zip(a, b, strict=True):
            assert x["window"] == y["window"]
            assert [v[0] for v in x["costs"]] == [v[0] for v in y["costs"]]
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


COUNTS = (
    "writes",
    "positive",
    "opposed",
    "from_parent",
    "reweighted",
    "retried",
    "mixed",
    "flip",
    "negative_flip",
    "parent_flip",
    "positive_hides_negative",
)


def channels(s, arm):
    audit = Counter(s["audit"])
    assert not set(audit).difference(COUNTS)
    assert (
        0
        <= audit["parent_flip"]
        <= audit["negative_flip"]
        <= audit["flip"]
        <= audit["positive"]
        <= audit["writes"]
    )
    assert audit["opposed"] <= audit["from_parent"] <= audit["writes"]
    assert audit["retried"] == sum(x[0] == "conflict" for x in s["requests"])
    assert 0 <= len(s["requests"]) <= 3 and len(s["contacts"]) == 3 + len(s["requests"])
    if arm != "retry":
        assert not audit["retried"]
    if arm == "local":
        assert not audit["parent_flip"] and audit["opposed"] == audit["reweighted"]
    if arm not in ("local", "evidence"):
        assert not audit["reweighted"]
    parts = np.array(s["parts"])
    assert parts.shape == (18, 4) and np.isfinite(parts).all()
    assert np.min(parts[:, :2]) >= -EPS
    pos, neg, cost, tag = parts.T
    assert np.all(tag >= -EPS) and np.all(tag <= pos + EPS)
    raw = pos - neg - cost
    q = np.array([*s["post"], s["executed_score"]])
    assert len(q) == 18 and np.isfinite(q).all()
    eligible = np.array([*s["mask"], False], dtype=bool)
    tagged = eligible & (tag > EPS)
    pos_rep = tagged & (q > EPS)
    ok = q[-1] > EPS
    sent = tag[-1] > EPS
    only = s["coarse"] and not s["fine"]
    blocked = np.any(eligible & (pos - cost > EPS)) and not np.any(eligible & (raw > EPS))
    selected = s["selected_source"] == "inherited"
    # Keep each decision as the unit. Tag and positive score must refer to the
    # very same action. Raw projections exclude the final execution penalties.
    out = {k: audit[k] for k in COUNTS}
    out.update(
        extra=len(s["requests"]),
        inherited_exec=int(selected),
        all_tag=int(tagged.any()),
        all_tag_pos=int(pos_rep.any()),
        all_exec_tag_pos=int(sent and ok),
        root_block=int(blocked),
        lost_at_execution=int(pos_rep.any() and not ok),
        no_signal_at_execution=int(pos_rep.any() and pos[-1] + neg[-1] <= EPS and not ok),
    )
    assert not np.any(pos_rep & (raw <= EPS))
    restricted = dict(
        no_tag=not (tag[:-1] > EPS).any(),
        masked_only=(tag[:-1] > EPS).any() and not tagged.any(),
        cost_block=tagged.any() and not (tagged & (pos - cost > EPS)).any(),
        score_block=(tagged & (raw > EPS)).any() and not pos_rep.any(),
        score_block_exec=sent and not ok and raw[-1] > EPS,
        new_on_exec=not pos_rep.any() and sent and ok,
        tagged=tagged.any(),
        tag_pos=pos_rep.any(),
        tag_raw_pos=(tagged & (raw > EPS)).any(),
        tag_pivotal=(pos_rep & (q - tag <= EPS)).any(),
        tag_block=(tagged & (pos - cost > EPS)).any() and not (tagged & (raw > EPS)).any(),
        any_pos=(eligible & (q > EPS)).any(),
        executed_pos=ok,
        executed_tag=sent,
        executed_tag_pos=sent and ok,
        moved_tag_pos=s["moved"] and pos_rep.any(),
        moved_exec_pos=s["moved"] and sent and ok,
        joint=pos_rep.any() and sent and ok,
        dropped=pos_rep.any() and not sent,
        dropped_zero=pos_rep.any() and not sent and pos[-1] + neg[-1] <= EPS and not ok,
    )
    out.update({k: int(only and v) for k, v in restricted.items()})
    return out


def cutoffs(root):
    # Preserve the first failure if a job is later repeated at the same cap.
    filename = root / "timeouts.csv"
    records = []
    for p in sorted((root / "trials").glob("*/*.cutoff")):
        seed, task = p.stem.split("_")
        for i, s in enumerate(p.read_text().splitlines(), 1):
            records.append(
                dict(arm=p.parent.name, seed=int(seed), task=task, attempt=i, step=int(s))
            )
    if records:
        save_table(filename, records)
    if not filename.exists():
        return set()
    with filename.open() as f:
        return {(r["arm"], int(r["seed"]), r["task"]) for r in csv.DictReader(f)}


def verify_equal(x, y):
    # CPU measurements differ. Every numeric field in the trajectory, including
    # search paths, all 18 channels, action values and dynamics calls must match.
    assert {k: v for k, v in x.items() if k not in ("log", "arm")} == {
        k: v for k, v in y.items() if k not in ("log", "arm")
    }
    for a, b in zip(x["log"], y["log"], strict=True):
        assert {k: v for k, v in a.items() if k != "cpu"} == {
            k: v for k, v in b.items() if k != "cpu"
        }


def common_history(base, variant):
    """Include the decision at first disagreement, exclude every later state."""
    out = Counter(shared=0, diverged=0, baseline_only=0, shared_only=0)
    keys = ("tagged", "tag_pos", "executed_tag_pos", "parent_flip", "positive")
    for x, y in zip(base["log"], variant["log"]):
        out["shared"] += 1
        left = channels(x, "scalar")
        right = channels(y, variant["arm"])
        left_only = x["coarse"] and not x["fine"]
        both = left_only and y["coarse"] and not y["fine"]
        out["baseline_only"] += int(left_only)
        out["shared_only"] += int(both)
        for k in keys:
            valid = both if k in keys[:3] else True
            out["base_" + k] += int(valid) * left[k]
            out["arm_" + k] += int(valid) * right[k]
        if x["action"] != y["action"]:
            out["diverged"] = 1
            break
        assert x["state"] == y["state"]
    if not out["diverged"]:
        assert len(base["log"]) == len(variant["log"])
    return dict(seed=base["seed"], task=base["task"], arm=variant["arm"], **out)


def flights(root, banks):
    shared = []
    lost = cutoffs(root)
    rows = []
    for group in GROUPS:
        files = [pack(root, "trials", group, a) for a in ARMS]
        pairs = [(c, t) for c in TEST if stream(c) == group for t in TASKS]
        for (c, t), bundle in zip(pairs, zip(*files, strict=True), strict=True):
            assert len({d["env"] for d in bundle}) == 1
            verify_equal(*bundle[:2])
            shared.extend(common_history(bundle[0], d) for d in bundle[1:])
            for a, d in zip(ARMS, bundle, strict=True):
                row = summary("trials", c, t, a, d, banks)
                assert not row["over_steps"] and not row["repeat_increments"]
                row.update(diagnose(d))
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
                row.update(dict(counts))
                rows.append(row)
            assert len({r["initial_miss"] for r in rows[-len(ARMS) :]}) == 1
        del files
    assert len(rows) == len(TEST) * len(TASKS) * len(ARMS)
    assert sum(r["cutoff"] for r in rows) == len(lost)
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
        acc.append(r)
    return acc


def contrasts(rows):
    # The same resampled seeds for every treatment, task and numerator/denominator.
    rng = np.random.default_rng(212)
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
        ("moved_tag_pos", "moved_only"),
        ("moved_exec_pos", "moved_only"),
        ("parent_flip", "positive"),
        ("negative_flip", "positive"),
        ("positive_hides_negative", "writes"),
        ("opposed", "from_parent"),
    ]
    for subset in ("all", "initial_miss"):
        series = {}
        for arm in ARMS:
            records = sorted(
                [r for r in rows if r["arm"] == arm], key=lambda r: (r["seed"], r["task"])
            )
            series[arm] = records
        keep = np.array([subset == "all" or r[subset] for r in series["scalar"]], dtype=bool)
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
            x0, y0 = values("scalar", key), values("scalar", denom)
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
