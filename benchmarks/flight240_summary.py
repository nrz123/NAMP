"""Reproduce the flight outcomes and measure delayed physical box entry."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight237_replay import check_pair
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight239_summary import EVENTS, contrast
from benchmarks.flight239_summary import episode as historical
from benchmarks.flight240 import ARMS, COLUMNS, SEEDS, STRESS, cases
from experiments.flight240 import MODES

VALUE_PAIRS = (("geometry", "far"), ("geometry_wind", "joint"))
WIND_PAIRS = (("R238", "wind"), ("geometry", "geometry_wind"), ("far", "joint"))
REFS = (
    *VALUE_PAIRS,
    *WIND_PAIRS,
    ("R238", "far"),
    ("R238", "joint"),
    ("R239", "joint"),
    ("wind", "joint"),
    ("pool", "joint"),
    ("pool", "wind"),
)
FIELDS = (
    "executed calls over150ms full fine_goal coarse_goal assess locked selected nominal "
    "late_joint late_pos early_joint early_pos adopted actual_joint actual_pos target_calls "
    "wind_checks wind_choices wind_changes wind_calls"
).split()


def read(r):
    return json.loads(r["audit"] or "{}")


def action(r):
    return list(map(float, r["action"].split()))


def check_log(r):
    d = read(r)
    count = Counter()
    if r["arm"] == "R239":
        assert not d
        return count
    assert bool(r["digest"]) == ("target" in d)
    if not d:
        return count
    assert r["full"] == "1" and not r["cut"]
    mode, robust = MODES[r["arm"]]
    if "eligible" in d:
        assert mode and d["eligible"] >= 0
        count["assess"] = 1
    if "target" in d:
        assert d["eligible"] and d["near"] >= 0.60
        ids = [t[0] for t in d["routes"]]
        assert len(set(ids)) == len(ids) <= 4 and d["live"] <= d["offered"]
        assert -1 <= d["adopted"] < len(ids)
        count.update(locked=1, selected=len(ids), target_calls=d["cost"])
        for i, hit, n, joint, pos, u in d["routes"]:
            assert 0 <= i < d["live"] and hit in (0, 1) and 2 <= n <= 17 - int(r["step"])
            assert 0 <= joint <= n and 0 <= pos <= n and (not joint or 0 < pos <= joint)
            count.update(
                nominal=hit,
                late_joint=int(joint > 2),
                late_pos=int(pos > 2),
                early_joint=int(0 < joint <= 2),
                early_pos=int(0 < pos <= 2),
            )
        if d["adopted"] >= 0:
            t = d["routes"][d["adopted"]]
            assert (
                t[1] == 1
                and action(r) == t[-1]
                and r["repair_selected"] == r["witness_decisions"] == "1"
            )
            count["adopted"] = 1
    if "wind" in d:
        w = d["wind"]
        assert robust and w["draws"] == 4 and 2 <= len(w["roots"]) <= 3
        assert w["roots"][w["choice"]] == action(r)
        wins, losses, margins = [np.array(w[k]) for k in ("wins", "losses", "margins")]
        assert np.all((wins >= 0) & (losses >= 0) & (wins + losses <= 4)) and np.all(
            (margins >= 0) & (margins <= 1)
        )
        score = (wins - losses) / 4 + 0.25 * margins
        np.testing.assert_array_equal(score, w["scores"])
        # R244 audits any second-stage challenge separately.
        initial = w.get("duel", {}).get("initial", w["choice"])
        assert initial == (int(score.argmax()) if score.max() - score[0] > 0.12 else 0)
        count.update(
            wind_checks=1,
            wind_choices=int(w["choice"] != 0),
            wind_changes=int(w["roots"][0] != action(r)),
            wind_calls=w["calls"],
        )
    assert 0 <= count["target_calls"] + count["wind_calls"] <= int(r["repair_calls"])
    return count


def exposure(key, cls, arm, rows):
    """Follow actual later steps, including replanning. Only credit safe endpoints."""
    scene, seed, task = key
    env = cls(seed, task)
    states = [env.s.copy()]
    for r in rows:
        if not r["cut"]:
            env.step(action(r))
            states.append(env.s.copy())
    for i, r in enumerate(rows):
        d = read(r)
        if "target" not in d:
            continue
        lo, hi = np.asarray(d["target"])
        assert len(lo) == 12 and np.all(hi > lo)
        x = states[i]
        axis = env.goal[:2] - x[:2]
        axis /= np.linalg.norm(axis)
        near = (np.where(axis >= 0, lo[:2], hi[:2]) - x[:2]) @ axis
        assert abs(near - d["near"]) < 1e-8
        assert near >= max(0.60, 0.30 * (x[6:8] @ axis) + 0.05) - 1e-9
        hits = []
        for n in (3, 12):
            first = next(
                (
                    k
                    for k, y in enumerate(states[i + 1 :], 1)
                    if env.event(y) >= 0 and np.all((lo[:n] <= y[:n]) & (y[:n] < hi[:n]))
                ),
                0,
            )
            hits.append(first)
        yield dict(
            scene=scene,
            seed=seed,
            task=task,
            arm=arm,
            step=i + 1,
            near=near,
            value=d["q"],
            candidates=d["eligible"],
            adopted=int(d["adopted"] >= 0),
            actual_pos_step=hits[0],
            actual_joint_step=hits[1],
        )


def episode(key, cls, arm, rows, targets):
    counts = Counter()
    original = []
    for r in rows:
        c = check_log(r)
        counts.update(c)
        if not r["cut"]:
            counts.update({k: int(r[k] or 0) for k in ("fine_goal", "coarse_goal")})
        if arm == "R239":
            original.append(dict(r, arm="value"))
        elif r["digest"]:
            # Split the extra winners from the legacy recovery counts, keep every call.
            original.append(
                dict(
                    r, digest="", repair_selected=str(int(r["repair_selected"]) - c["adopted"])
                )
            )
        else:
            original.append(r)
    base = historical(key, cls, arm, original)
    if counts["locked"]:
        seen = list(exposure(key, cls, arm, rows))
        assert len(seen) == counts["locked"]
        targets.extend(seen)
        for t in seen:
            if t["adopted"]:
                counts.update(
                    actual_joint=int(t["actual_joint_step"] > 2),
                    actual_pos=int(t["actual_pos_step"] > 2),
                )
    return {k: base[k] for k in ("scene", "seed", "task", "arm", "outcome", "cpu", "error")} | {
        k: base[k] if k in ("executed", "calls", "over150ms", "full") else counts[k]
        for k in FIELDS
    }


def selection(key, step, a, b, x, y):
    rec = dict(
        scene=key[0],
        seed=key[1],
        task=key[2],
        step=step,
        reference=a,
        comparison=b,
        retargeted=int(x["target"] != y["target"]),
        repicked=int({t[0] for t in x["routes"]} != {t[0] for t in y["routes"]}),
        routes=len(x["routes"]),
    )
    for label, log in (("original", x), ("guided", y)):
        rec[label + "_q"] = log["q"]
        rec[label + "_near"] = log["near"]
        rec[label + "_goal"] = sum(t[1] for t in log["routes"])
        rec[label + "_joint"] = sum(t[3] > 2 for t in log["routes"])
        rec[label + "_pos"] = sum(t[4] > 2 for t in log["routes"])
        rec[label + "_adopted"] = int(log["adopted"] >= 0)
    return rec


def pair(key, seq, results, a, b, matched):
    change = policy = checks = retargeted = repicked = 0
    before = after = ""
    for i, (x, y) in enumerate(zip(seq[a], seq[b]), 1):
        if x["cut"] or y["cut"]:
            break
        if not policy and (a, b) in (*VALUE_PAIRS, *WIND_PAIRS):
            assert x["digest"] == y["digest"], (key, a, b, i)
            dx, dy = read(x), read(y)
            basecost = [
                int(r["calls"]) - d.get("cost", 0) - d.get("wind", {}).get("calls", 0)
                for r, d in ((x, dx), (y, dy))
            ]
            assert basecost[0] == basecost[1], (key, i, basecost)
            if (a, b) in VALUE_PAIRS and x["digest"]:
                checks += 1
                assert dx["live"] == dy["live"] and len(dx["routes"]) == len(dy["routes"])
                matched.append(selection(key, i, a, b, dx, dy))
                retargeted += int(dx["target"] != dy["target"])
                repicked += int({t[0] for t in dx["routes"]} != {t[0] for t in dy["routes"]})
            if (a, b) in WIND_PAIRS:
                assert dx.get("target") == dy.get("target") and dx.get("routes") == dy.get(
                    "routes"
                )
                if "wind" in dy:
                    checks += 1
                    assert dy["wind"]["roots"][0] == action(x)
                    repicked += int(dy["wind"]["choice"] > 0)
        if a != "pool" and not policy and x["policy"] != y["policy"]:
            policy = i
        if action(x) != action(y):
            change = i
            before, after = x["action"], y["action"]
            break
    x, y = [results[arm]["outcome"] for arm in (a, b)]
    cut = int(any(v in ("cpu", "calls") for v in (x, y)))
    if not change and not cut:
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
        action_step=change,
        policy_step=policy,
        checks=checks,
        repicked=repicked,
        retargeted=retargeted,
        old_action=before,
        new_action=after,
    )


def analyze(groups, keys, output):
    designs = dict(courses())
    assert set(groups) == {(*k, a) for k in keys for a in ARMS}
    episodes, pairs, targets, matched = [], [], [], []
    for key in keys:
        scene, seed, task = key
        cls = designs[scene]
        if scene.endswith("-1"):
            check_pair(cls, designs[scene[:-2] + "+1"], seed, task)
        if scene.startswith("gust"):
            quiet = designs["slot" + scene[-2:]](seed, task)
            strong = cls(seed, task)
            for attr in ("s", "goal", "centers"):
                np.testing.assert_array_equal(getattr(quiet, attr), getattr(strong, attr))
            np.testing.assert_array_equal(3 * quiet.wind, strong.wind)
        seq = {a: groups[(*key, a)] for a in ARMS}
        results = {a: episode(key, cls, a, seq[a], targets) for a in ARMS}
        episodes.extend(results.values())
        pairs.extend(pair(key, seq, results, a, b, matched) for a, b in REFS)
    output.mkdir(parents=True, exist_ok=True)
    write(output / "episodes.csv", episodes)
    write(output / "pairs.csv", pairs)
    if matched:
        write(output / "matched.csv", matched)
    if targets:
        write(output / "targets.csv", targets)
    return episodes, pairs


def audit(paths, output):
    groups = trials(paths, COLUMNS)
    keys = sorted((scene, s, t) for i in range(8) for scene, _, s, t, _ in cases(i))
    episodes, pairs = analyze(groups, keys, output)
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
                    **{k: sum(r[k] for r in rows) for k in FIELDS},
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
    write(output / "summary.csv", summary)
    write(output / "contrasts.csv", contrasts)
    (output / "traces").mkdir(exist_ok=True)
    files = defaultdict(list)
    for (scene, seed, task, arm), seq in sorted(groups.items()):
        batch = "stress_" if seed in STRESS else ""
        part = "control" if arm in ("R238", "R239", "pool", "wind") else "target"
        files[batch + scene + "_" + part].extend(seq)
    for k, rows in files.items():
        write(output / "traces" / (k + ".csv"), rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    audit(args.paths, args.output)
