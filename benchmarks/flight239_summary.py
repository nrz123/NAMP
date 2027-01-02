"""Re-execute recorded actions, audit identical pools, and summarize by seed."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight233_replay import replay
from benchmarks.flight234_summary import write
from benchmarks.flight236_summary import verify
from benchmarks.flight237_replay import check_pair
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight239 import ARMS, COLUMNS, SEEDS, STRESS, cases

INDICATORS = "executed calls over150ms full searches offered live selected predicted joint spatial late_joint late_spatial adopted extra_calls".split()
EVENTS = ("success", "post", "boundary", "limit", "calls_cut", "cpu_cut")
REFS = (
    ("R238", "geometry"),
    ("R238", "value"),
    ("geometry", "value"),
    ("pool", "value"),
    ("pool", "R238"),
)


def audit_row(row):
    assert bool(row["routes"]) == bool(row["digest"])
    if not row["routes"]:
        return Counter()
    assert row["arm"] in ("geometry", "value") and row["full"] == "1" and not row["cut"]
    data = json.loads(row["routes"])
    options = data["selected"]
    assert 0 <= data["cost"] <= int(row["repair_calls"])
    assert data["targets"] > 0 and data["offered"] % 2 == 0
    assert len(options) <= 4 and len(options) <= data["live"] <= data["offered"]
    assert len({c[0] for c in options}) == len(options)
    adopted = data["adopted"]
    assert -1 <= adopted < len(options)
    if adopted >= 0:
        assert options[adopted][3] and row["witness_decisions"] == row["repair_selected"] == "1"
    result = Counter(
        searches=1,
        adopted=int(adopted >= 0),
        offered=data["offered"],
        live=data["live"],
        selected=len(options),
        extra_calls=data["cost"],
    )
    for i, k, q, hit, n, joint, spatial in options:
        assert 0 <= i < data["live"] and 0 <= k < data["targets"] and np.isfinite(q)
        assert hit in (0, 1) and 2 <= n <= 17 - int(row["step"])
        assert 0 <= joint <= n and 0 <= spatial <= n and (not joint or 0 < spatial <= joint)
        result.update(
            predicted=hit,
            joint=int(joint > 0),
            spatial=int(spatial > 0),
            late_joint=int(joint > 2),
            late_spatial=int(spatial > 2),
        )
    return result


def episode(key, cls, arm, rows):
    scene, seed, task = key
    if arm == "pool":
        result, error = replay(cls, seed, task, arm, rows)
    else:
        # "repairs" counts the original schedules only. A new winning
        # continuation shares their commit path, so split that indicator
        # before checking the old subset. All costs stay on the ledger.
        original = []
        for r in rows:
            new = audit_row(r)["adopted"]
            old = int(r["repair_selected"] or 0) - new
            assert old >= 0
            original.append(dict(r, repair_selected=str(old)))
        result, error = verify(scene, cls, seed, task, "R236-G", original)
    counts = Counter()
    for r in rows:
        counts.update(audit_row(r))
        counts.update(
            executed=int(not r["cut"]),
            calls=int(r["calls"]),
            over150ms=int(float(r["cpu"]) > 0.15),
            full=int(r["full"] or 0) if not r["cut"] else 0,
        )
    return dict(
        scene=scene,
        seed=seed,
        task=task,
        arm=arm,
        outcome=result,
        cpu=round(sum(float(r["cpu"]) for r in rows), 8),
        error=round(error, 10),
        **{k: counts[k] for k in INDICATORS},
    )


def compare_routes(key, step, left, right, u, v):
    result = dict(
        scene=key[0],
        seed=key[1],
        task=key[2],
        step=step,
        offered=u["offered"],
        live=u["live"],
        targets=u["targets"],
        n=len(u["selected"]),
        changed=int(left["action"] != right["action"]),
    )
    for label, item, row in (("geometry", u, left), ("value", v, right)):
        ids = sorted(c[0] for c in item["selected"])
        summary = audit_row(row)
        result[label + "_action"] = row["action"]
        result[label + "_ids"] = " ".join(map(str, ids))
        result[label + "_sum_q"] = sum(c[2] for c in item["selected"])
        for k in (
            "predicted",
            "joint",
            "late_joint",
            "spatial",
            "late_spatial",
            "adopted",
            "extra_calls",
        ):
            result[label + "_" + k] = summary[k]
    return result


def pair(key, seq, episodes, a, b, decisions):
    # Compare identical histories up to and including the first changed control
    # or feedback schedule. Count actual action divergence separately.
    action = policy = checks = repicked = retargeted = 0
    for i, (left_row, r) in enumerate(zip(seq[a], seq[b]), 1):
        if left_row["cut"] or r["cut"]:
            break
        if not policy and a == "geometry":
            assert left_row["digest"] == r["digest"], (key, i)
            if left_row["digest"]:
                checks += 1
                u, v = [json.loads(t["routes"]) for t in (left_row, r)]
                for name in ("offered", "live", "targets"):
                    assert u[name] == v[name]
                assert int(left_row["calls"]) - u["cost"] == int(r["calls"]) - v["cost"]
                left, right = [{c[0]: c[1] for c in x["selected"]} for x in (u, v)]
                assert len(left) == len(right)
                decisions.append(compare_routes(key, i, left_row, r, u, v))
                repicked += int(left.keys() != right.keys())
                retargeted += int(any(left[j] != right[j] for j in left.keys() & right.keys()))
        if a != "pool" and not policy and left_row["policy"] != r["policy"]:
            policy = i
        if left_row["action"] != r["action"]:
            action = i
            break
    x, y = [episodes[arm]["outcome"] for arm in (a, b)]
    cut = int(any(v in ("cpu", "calls") for v in (x, y)))
    if not cut and not action:
        assert x == y and len(seq[a]) == len(seq[b])
    return dict(
        scene=key[0],
        seed=key[1],
        task=key[2],
        reference=a,
        comparison=b,
        before=x,
        after=y,
        cut=cut,
        gain=int(y == "success") - int(x == "success"),
        action_step=action,
        policy_step=policy,
        checks=checks,
        repicked=repicked,
        retargeted=retargeted,
    )


def contrast(scope, rows):
    by_seed = defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(r["gain"])
    assert len(set(map(len, by_seed.values()))) == 1
    delta = np.array([np.mean(by_seed[k]) * 100 for k in sorted(by_seed)])
    sampled = np.random.default_rng(239).choice(delta, (20000, len(delta))).mean(axis=1)
    lo, hi = np.quantile(sampled, [0.025, 0.975])
    return dict(
        scope=scope,
        reference=rows[0]["reference"],
        comparison=rows[0]["comparison"],
        seeds=len(delta),
        pairs=len(rows),
        cuts=sum(r["cut"] for r in rows),
        gained=sum(r["gain"] == 1 for r in rows),
        lost=sum(r["gain"] == -1 for r in rows),
        clean_gained=sum(r["gain"] == 1 and not r["cut"] for r in rows),
        clean_lost=sum(r["gain"] == -1 and not r["cut"] for r in rows),
        pp=round(delta.mean(), 4),
        lo=round(lo, 4),
        hi=round(hi, 4),
        action_changed=sum(r["action_step"] > 0 for r in rows),
        **{k: sum(r[k] for r in rows) for k in ("checks", "repicked", "retargeted")},
    )


def audit(paths, output):
    groups = trials(paths, COLUMNS)
    designs = dict(courses())
    keys = sorted((scene, s, t) for i in range(4) for _, scene, _, s, _, t in cases(i))
    assert set(groups) == {(*k, a) for k in keys for a in ARMS}
    episodes, pairs, by_scene = [], [], defaultdict(list)
    decisions = []
    for key in keys:
        scene, seed, task = key
        cls = designs[scene]
        if scene.startswith("gust") and seed in SEEDS:
            quiet = designs["slot" + scene[-2:]](seed, task)
            strong = cls(seed, task)
            for attr in ("s", "goal", "centers"):
                np.testing.assert_array_equal(getattr(quiet, attr), getattr(strong, attr))
            np.testing.assert_array_equal(3 * quiet.wind, strong.wind)
        if scene.endswith("-1"):
            check_pair(cls, designs[scene[:-2] + "+1"], seed, task)
        seq = {a: groups[(*key, a)] for a in ARMS}
        results = {a: episode(key, cls, a, seq[a]) for a in ARMS}
        episodes.extend(results.values())
        pairs.extend(pair(key, seq, results, a, b, decisions) for a, b in REFS)
        for a in ARMS:
            by_scene[("stress_" if seed in STRESS else "") + scene].extend(seq[a])
    summary, contrasts = [], []
    for name, seeds, course in [
        ("primary", SEEDS, ""),
        ("replication", STRESS, ""),
        *((k, SEEDS, k) for k in ("bank", "window", "slot", "gust")),
    ]:

        def inside(r):
            return r["seed"] in seeds and r["scene"].startswith(course)

        for arm in ARMS:
            rows = [r for r in episodes if inside(r) and r["arm"] == arm]
            count = Counter(
                e["outcome"] + ("_cut" if e["outcome"] in ("cpu", "calls") else "")
                for e in rows
            )
            assert sum(count[k] for k in EVENTS) == len(rows)
            summary.append(
                dict(
                    scope=name,
                    arm=arm,
                    n=len(rows),
                    **{k: count[k] for k in EVENTS},
                    cpu=round(sum(r["cpu"] for r in rows), 6),
                    max_error=max(r["error"] for r in rows),
                    **{k: sum(r[k] for r in rows) for k in INDICATORS},
                )
            )
        for a, b in REFS:
            contrasts.append(
                contrast(
                    name,
                    [
                        r
                        for r in pairs
                        if inside(r) and (r["reference"], r["comparison"]) == (a, b)
                    ],
                )
            )
    (output / "traces").mkdir(parents=True, exist_ok=True)
    write(output / "decisions.csv", decisions)
    switches = []
    for r in pairs:
        if r["reference"] != "geometry" or not r["action_step"]:
            continue
        detail = {}
        for arm in ("geometry", "value"):
            row = groups[r["scene"], r["seed"], r["task"], arm][r["action_step"] - 1]
            detail[arm + "_action"] = row["action"]
            detail[arm + "_adopted"] = audit_row(row)["adopted"]
        switches.append(dict(r, **detail))
    write(output / "switches.csv", switches)
    for k, rows in by_scene.items():
        write(output / "traces" / (k + ".csv"), rows)
    for k, rows in (
        ("episodes", episodes),
        ("pairs", pairs),
        ("summary", summary),
        ("contrasts", contrasts),
    ):
        write(output / (k + ".csv"), rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    audit(args.paths, args.output)
