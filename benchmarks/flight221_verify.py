"""Verify held-out flights by replay and reconstruct all tables. No search is rerun."""

import argparse
import csv
import gzip
import hashlib
from pathlib import Path
from statistics import mean

import numpy as np

from benchmarks.flight221_run import ARMS, study
from experiments import flight221
from experiments.flight221_continue import PREVIOUS, SCHEDULES
from experiments.flight_training import CAP, LIMIT
from experiments.hover180 import read
from experiments.hover181 import stream
from scenarios.flight203 import TASKS, Flight

SEEDS = list(flight221.TEST)
KEYS = [(s, t) for s in SEEDS for t in TASKS]


def save(dest, rows):
    with dest.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def check_train(root, stage):
    rows = []
    banks = {}
    for group in ("a", "b"):
        start = read(root / "start" / group / "training.json.gz")["end"]
        for a in ARMS:
            child = root / stage / a / group
            if stage in PREVIOUS:
                start = read(root / PREVIOUS[stage] / a / group / "training.json.gz")["end"]
            r = read(child / "training.json.gz")
            assert all(r[k] == v for k, v in study.metadata(a, group, start).items())
            end = r["end"]
            raw = gzip.decompress((child / "learned.json.gz").read_bytes())
            assert hashlib.sha256(raw).hexdigest() == end["state_sha256"]
            banks[a, group] = end["state_sha256"]
            episodes = r["episodes"]
            tasks = study.tasks(group) if stage == "training" else SCHEDULES[stage][group]
            assert [(e["seed"], e["task"]) for e in episodes] == tasks
            assert not set(SEEDS) & {e["seed"] for e in episodes}
            pairs = sum(len(e["window"]["pairs"]) for e in episodes)
            updates = sum(len(e["window"]["updates"]) for e in episodes)
            assert end["visits"] - start["visits"] == 2 * pairs
            assert end["branches"] - start["branches"] == len(episodes)
            assert end["c_updates"] - start["c_updates"] == updates
            assert (end["c_sha256"] != start["c_sha256"]) == bool(updates)
            assert all(0 < n <= CAP and 0 < t <= LIMIT for e in episodes for n, t in e["costs"])
            for e in episodes:
                if e["cutoff"]:
                    assert not e["window"]["pairs"] and not e["window"]["updates"]
            rows.append(
                dict(
                    arm=a,
                    group=group,
                    windows=len(episodes),
                    cutoffs=sum(bool(e["cutoff"]) for e in episodes),
                    updates=updates,
                    feedback_pairs=pairs,
                    new_visits=int(2 * pairs),
                    c_start=start["c_updates"],
                    c_end=end["c_updates"],
                    puct_start=int(start["visits"]),
                    puct_end=int(end["visits"]),
                    translated=sum(
                        e["metrics"].get("translated_predictions", 0) for e in episodes
                    ),
                    before=start["state_sha256"],
                    after=end["state_sha256"],
                )
            )
    save(root / f"{stage}.csv", rows)
    return banks


def check_flight(d):
    seed, task, arm = d["seed"], d["task"], d["arm"]
    e = Flight(seed, task)
    log, stop = d["log"], d["stop"]
    top = []
    fine = upper = moved = depth = 0
    peaks = []
    for s in log:
        assert not e.event(e.s) and 0 < s["calls"] <= CAP and 0 < s["cpu"] <= LIMIT
        np.testing.assert_allclose(e.step(s["action"]), s["state"], rtol=0, atol=1e-10)
        passes = s["policy"]
        assert 3 <= len(passes) <= 6 and len(passes) == len(s["paths"]) == len(s["values"])
        assert np.isfinite(s["values"]).all()
        assert s["metrics"]["translated_predictions"] == 0 or arm != "off"
        assert (
            s["metrics"]["geometry_sources"]
            == s["metrics"]["geometry_actions"] + s["metrics"]["removed_self_loops"]
        )
        step_depth = 0
        for k, (row, path) in enumerate(zip(passes, s["paths"])):
            contacts = row["contacts"]
            assert len(contacts) == 1 + len(path) and row["free"] == (k < 3)
            assert row["error"] < 1e-9 and 0 < row["nodes"] <= 20
            assert all(0 <= v[0] <= 1 + 1e-9 and v[3] > 0 for v in contacts)
            for prev, now in zip(contacts, contacts[1:]):
                assert now[3] <= 20
            step_depth = max(step_depth, len(path))
            fine = max(fine, contacts[0][0])
            upper = max([upper] + [v[0] for v in contacts[1:]])
            moved = max([moved] + [v[0] for v in contacts[1:] if not v[1]])
            w = np.array(row["weights"])
            assert len(w) == 17 + int(row["extra"] is not None) and np.all(w >= 0)
            assert abs(sum(w) - int(bool(row["live"]))) < 1e-9
            if k < 3 and row["live"]:
                live = row["live"]
                z = np.asarray(row["scores"])[live]
                expected = np.exp((z - max(z)) / 0.06)
                assert np.allclose(w[live], expected / expected.sum(), rtol=0, atol=1e-12)
        peaks.append(step_depth)
        depth = max(depth, step_depth)
        if all(r["live"] for r in passes[:3]):
            top.append([max(r["weights"]) for r in passes[:3]])
    assert e.event(e.s) == d["event"]
    reason = stop["reason"] if stop else ""
    if stop:
        assert not d["event"] and stop["step"] == len(log) + 1 <= e.limit
        assert reason in ("cpu", "calls", "invalid_meter") and 0 <= stop["calls"] <= CAP
        assert reason != "calls" or stop["calls"] == CAP
    else:
        assert d["event"] or len(log) == e.limit
    costs = log + ([stop] if stop else [])
    row = dict(
        arm=arm,
        seed=seed,
        task=task,
        steps=len(log),
        attempts=len(costs),
        success=int(e.event(e.s) == 1),
        boundary=int(e.event(e.s) == -1),
        height=int(abs(e.s[2]) >= 1),
        timeout=int(not stop and not e.event(e.s)),
        cpu_cut=int(reason == "cpu"),
        calls_cut=int(reason == "calls"),
        invalid_meter=int(reason == "invalid_meter"),
        completed=int(not stop),
        fine=int(fine > 0),
        upper=int(upper > 0),
        nonroot=int(moved > 0),
        positive=int(max(fine, upper) > 0),
        coarse_only=int(upper > 0 and not fine),
        meaningful=int(max(fine, upper) >= 0.01),
        fine_mass=fine,
        coarse_mass=upper,
        coarse=int(depth > 0),
        levels=depth,
        coarse_steps=sum(bool(x) for x in peaks),
        calls=sum(s["calls"] for s in costs),
        cpu=sum(s["cpu"] for s in costs),
        velocity_hits=sum(s["metrics"]["velocity_hits"] for s in costs),
        rechecks=sum(s["metrics"]["velocity_rechecks"] for s in costs),
        translated=sum(s["metrics"]["translated_predictions"] for s in costs),
        off_chain=sum(s["metrics"]["off_chain_leaves"] for s in log),
        sources=sum(s["metrics"]["geometry_sources"] for s in log),
        loops=sum(s["metrics"]["removed_self_loops"] for s in log),
        restored_hits=d["hits"],
        checkpoint=d["checkpoint"],
    )
    assert (
        sum(
            row[k]
            for k in ("success", "boundary", "timeout", "cpu_cut", "calls_cut", "invalid_meter")
        )
        == 1
    )
    return row, top


def summarize(rows):
    out = dict(
        arm=rows[0]["arm"],
        task=rows[0]["task"] if len(rows) == len(SEEDS) else "all",
        n=len(rows),
    )
    for f in (
        "success boundary height timeout completed cpu_cut calls_cut invalid_meter fine upper nonroot positive "
        "coarse_only meaningful coarse coarse_steps steps attempts translated velocity_hits rechecks off_chain sources loops restored_hits calls cpu"
    ).split():
        out[f] = sum(r[f] for r in rows)
    out["max_coarse_levels"] = max(r["levels"] for r in rows)
    out["calls_per_attempt"] = out["calls"] / out["attempts"]
    out["cpu_ms_per_attempt"] = out["cpu"] * 1000 / out["attempts"]
    out["success_pct"] = 100 * out["success"] / len(rows)
    out["positive_but_failed"] = sum(r["positive"] and not r["success"] for r in rows)
    out["no_positive_but_success"] = sum(not r["positive"] and r["success"] for r in rows)
    return out


def paired(index):
    rng = np.random.default_rng(220)
    draws = np.concatenate(
        [
            rng.choice([i for i, s in enumerate(SEEDS) if stream(s) == g], size=(20000, 8))
            for g in ("a", "b")
        ],
        axis=1,
    )
    rows = []
    for control_arm in ("coarse", "off"):
        for key in (
            "success",
            "completed",
            "boundary",
            "height",
            "coarse",
            "positive",
            "upper",
            "nonroot",
            "coarse_only",
            "meaningful",
        ):
            diff = np.array(
                [index["split", s, t][key] - index[control_arm, s, t][key] for s, t in KEYS]
            )
            by_seed = diff.reshape(len(SEEDS), len(TASKS)).mean(axis=1)
            ci = np.percentile(by_seed[draws].mean(axis=1) * 100, [2.5, 97.5])
            rows.append(
                dict(
                    reference=control_arm,
                    metric=key,
                    added=int((diff > 0).sum()),
                    lost=int((diff < 0).sum()),
                    change_pp=100 * diff.mean(),
                    low_pp=ci[0],
                    high_pp=ci[1],
                )
            )
    return rows


def main(root):
    check_train(root, "training")
    banks = check_train(root, "extended")
    for stage in ("followup", "fresh"):
        if (root / stage).exists():
            check_train(root, stage)
    index = {}
    probs = {a: [] for a in ARMS}
    matches = []
    for seed, task in KEYS:
        data = {}
        for a in ARMS:
            d = read(root / "trials" / a / f"{seed}_{task}.json.gz")
            assert (d["arm"], d["seed"], d["task"]) == (a, seed, task)
            assert d["checkpoint"] == banks[a, stream(seed)]
            row, p = check_flight(d)
            index[a, seed, task] = row
            probs[a].extend(p)
            data[a] = d
        assert len({r["env"] for r in data.values()}) == 1
        for ref in ("coarse", "off"):
            x, y = data[ref], data["split"]
            for i, (u, v) in enumerate(zip(x["log"], y["log"])):
                same = u["action"] == v["action"]
                matches.append(
                    dict(
                        seed=seed,
                        task=task,
                        reference=ref,
                        step=i + 1,
                        same_action=int(same),
                        same_nodes=int(u["paths"] == v["paths"]),
                        same_values=int(u["values"] == v["values"]),
                        coarse_step=int(any(v["paths"])),
                        calls_before=u["calls"],
                        calls_after=v["calls"],
                        cpu_before=u["cpu"],
                        cpu_after=v["cpu"],
                        same_policy=int(u["policy"] == v["policy"]),
                        velocity_hits=v["metrics"]["velocity_hits"],
                        reused=v["metrics"]["translated_predictions"],
                    )
                )
                if not same:
                    break
                assert u["state"] == v["state"]
    summary = []
    concentration = []
    for a in ARMS:
        subset = [index[a, s, t] for s, t in KEYS]
        summary.append(summarize(subset))
        summary.extend(summarize([r for r in subset if r["task"] == t]) for t in TASKS)
        w = np.array(probs[a])
        concentration.append(
            dict(
                arm=a,
                n=len(w),
                peak_1=mean(w[:, 0]),
                peak_2=mean(w[:, 1]),
                peak_3=mean(w[:, 2]),
                strictly_rising=int(((w[:, 0] < w[:, 1]) & (w[:, 1] < w[:, 2])).sum()),
            )
        )
        print(summary[-8], flush=True)
    save(root / "flights.csv", list(index.values()))
    save(root / "summary.csv", summary)
    save(root / "paired.csv", paired(index))
    save(root / "concentration.csv", concentration)
    save(root / "common_prefix.csv", matches)
    print(
        "Verified",
        len(index),
        "episodes and",
        sum(r["steps"] for r in index.values()),
        "executions.",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    main(ap.parse_args().root)
