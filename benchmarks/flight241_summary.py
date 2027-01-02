"""Audit R241 action histories, physical arrival speeds and common-region comparisons."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight237_replay import check_pair
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight239_summary import EVENTS, contrast
from benchmarks.flight240_cross import path
from benchmarks.flight240_summary import FIELDS as PRIOR
from benchmarks.flight240_summary import action, episode, read
from benchmarks.flight241 import ARMS, COLUMNS, SEEDS, STRESS, cases
from namp.entry_choice import RULES

MATCH = (
    ("joint", "fixed"),
    ("joint", "support"),
    ("joint", "reach"),
    ("support", "reach"),
    ("reach", "gate"),
    ("joint", "gate"),
)
REFS = (
    *MATCH,
    ("wind", "reach"),
    ("wind", "gate"),
    ("R238", "wind"),
    ("R238", "reach"),
    ("R238", "gate"),
    ("pool", "reach"),
    ("pool", "gate"),
)
FIELDS = (
    *PRIOR,
    *"opportunities alternatives changed skipped nominal_speed arrivals speed adopted_speed".split(),
)


def arrival(states, target):
    lo, hi = np.asarray(target)
    inside = ((states[:, :3] >= lo[:3]) & (states[:, :3] < hi[:3])).all(axis=1)
    if not inside.any() or inside[:2].any():
        return 0, 0, None
    k = int(inside.argmax())
    v = states[k, 6:9]
    error = np.linalg.norm(v - np.clip(v, lo[6:9], hi[6:9]))
    return k + 1, int(np.all((v >= lo[6:9]) & (v < hi[6:9]))), float(error)


def evidence(arm, d):
    e = d["entry"]
    assert arm in RULES and e["paths"] >= 0 and 1 <= e["siblings"] <= d["eligible"]
    for i, score, total, rate in (e["initial"], e["selected"]):
        assert 0 <= i < d["eligible"] and np.isfinite(score)
        assert 0 <= total <= e["paths"] and 0 <= rate <= 1
    _, _, t, v = e["selected"]
    assert e["skipped"] == (arm == "gate" and (t < 1 or v < 0.25))
    assert e["skipped"] == ("target" not in d)
    if arm == "fixed":
        assert e["same_place"] and e["initial"][2] == e["selected"][2]

    def rank(row):
        _, score, t, v = row
        return (
            score
            + 0.65 * t / max(1, e["paths"])
            + (0.65 * (v - 0.5) if arm != "support" else 0)
        )

    assert rank(e["initial"]) <= rank(e["selected"]) + 1e-10
    return Counter(
        opportunities=1,
        alternatives=int(e["siblings"] > 1),
        changed=int(e["selected"][0] != e["initial"][0]),
        skipped=int(e["skipped"]),
    )


def replay(key, cls, arm, rows, records):
    # All four treatments inherit the R240 joint planner's costs and safety rules.
    legacy = [dict(r, arm="joint") for r in rows] if arm in RULES else rows
    base = episode(key, cls, arm, legacy, [])
    diag = Counter()
    states = path(cls, key[1], key[2], rows) if base["locked"] else None
    for i, row in enumerate(rows):
        d = read(row)
        e = d.get("entry")
        if e:
            diag.update(evidence(arm, d))
        if "target" not in d:
            continue
        lo, hi = np.array(d["target"])[:, 6:9]
        assert len(d["arrivals"]) == len(d["routes"])
        speed = 0
        for vel, route in zip(d["arrivals"], d["routes"], strict=True):
            if route[4] > 2:
                assert vel is not None
                speed += int(np.all((lo <= vel) & (vel < hi)))
        step, ok, error = arrival(states[i + 1 :], d["target"])
        adopted = d["adopted"] >= 0
        diag.update(
            nominal_speed=speed,
            arrivals=int(bool(step)),
            speed=ok,
            adopted_speed=int(adopted) * ok,
        )
        records.append(
            dict(
                scene=key[0],
                seed=key[1],
                task=key[2],
                arm=arm,
                step=i + 1,
                near=d["near"],
                q=d["q"],
                paths=e["paths"] if e else "",
                weight=e["selected"][2] if e else "",
                conditional=e["selected"][3] if e else "",
                speed_volume=float(np.prod(hi - lo)),
                nominal_pos=sum(z[4] > 2 for z in d["routes"]),
                nominal_speed=speed,
                adopted=int(adopted),
                arrival_step=step,
                velocity_ok=ok,
                error=error,
            )
        )
    if arm in RULES:
        assert diag["opportunities"] == base["locked"] + diag["skipped"]
    base.update({k: diag[k] for k in FIELDS if k not in PRIOR})
    return base, states


def compare_targets(key, step, a, b, x, y, paths):
    old, new = x["target"], y["target"]

    def same(i):
        return all(lo[i : i + 3] == hi[i : i + 3] for lo, hi in zip(old, new, strict=True))

    if b == "fixed":
        assert same(0)
    if a == "reach" and b == "gate":
        assert old == new
    rec = dict(
        scene=key[0],
        seed=key[1],
        task=key[2],
        step=step,
        reference=a,
        comparison=b,
        same_position=int(same(0)),
        same_velocity=int(same(6)),
        change=int(old != new),
        picks=int({r[0] for r in x["routes"]} != {r[0] for r in y["routes"]}),
        choices=len(x["routes"]),
        siblings=y["entry"]["siblings"],
        old_near=x["near"],
        new_near=y["near"],
        old_q=x["q"],
        new_q=y["q"],
    )
    np.testing.assert_array_equal(paths[a][:step], paths[b][:step])
    for label, d in (("old", x), ("new", y)):
        info = d["entry"]["selected"] if "entry" in d else y["entry"]["initial"]
        rec[label + "_support"] = info[2] / max(1, y["entry"]["paths"])
        rec[label + "_prob"] = info[3]
        rec[label + "_nominal"] = sum(z[1] for z in d["routes"])
        rec[label + "_pos"] = sum(z[4] > 2 for z in d["routes"])
        lo, hi = np.asarray(d["target"])[:, 6:9]
        rec[label + "_volume"] = float(np.prod(hi - lo))
        rec[label + "_speed"] = sum(
            int(np.all((lo <= v) & (v < hi)))
            for v, z in zip(d["arrivals"], d["routes"], strict=True)
            if z[4] > 2
        )
        for tag, arm in (("a", a), ("b", b)):
            k, hit, err = arrival(paths[arm][step:], d["target"])
            rec[tag + "_" + label + "_pos"] = int(k > 0)
            rec[tag + "_" + label + "_speed"] = hit
            rec[tag + "_" + label + "_error"] = err
    return rec


def pair(key, seq, results, paths, a, b, matched):
    change = policy = checks = repicked = retargeted = bypassed = 0
    before = after = ""
    for i, (lrow, rrow) in enumerate(zip(seq[a], seq[b]), 1):
        if lrow["cut"] or rrow["cut"]:
            break
        if not policy and (a, b) in MATCH:
            x, y = read(lrow), read(rrow)
            assert x.get("eligible") == y.get("eligible"), (key, a, b, i)
            costs = [
                int(r["calls"]) - d.get("cost", 0) - d.get("wind", {}).get("calls", 0)
                for r, d in ((lrow, x), (rrow, y))
            ]
            assert costs[0] == costs[1], (key, i, costs)
            if a in RULES and "entry" in x:
                for k in ("paths", "initial", "siblings"):
                    assert x["entry"][k] == y["entry"][k]
                if a == "reach":
                    assert x["entry"]["selected"] == y["entry"]["selected"]
            if y.get("entry", {}).get("skipped"):
                assert b == "gate" and "target" in x
                bypassed += 1
            else:
                assert lrow["digest"] == rrow["digest"], (key, i)
                if lrow["digest"]:
                    assert len(x["routes"]) == len(y["routes"])
                    rec = compare_targets(key, i, a, b, x, y, paths)
                    matched.append(rec)
                    checks += 1
                    repicked += rec["picks"]
                    retargeted += rec["change"]
        if a != "pool" and not policy and lrow["policy"] != rrow["policy"]:
            policy = i
        if action(lrow) != action(rrow):
            change = i
            before, after = lrow["action"], rrow["action"]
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
        bypassed=bypassed,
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
        results, paths = {}, {}
        for a in ARMS:
            results[a], paths[a] = replay(key, cls, a, seq[a], targets)
        episodes.extend(results.values())
        pairs.extend(pair(key, seq, results, paths, a, b, matched) for a, b in REFS)
    output.mkdir(parents=True, exist_ok=True)
    for k, data in (
        ("episodes", episodes),
        ("pairs", pairs),
        ("targets", targets),
        ("matched", matched),
    ):
        if data:
            write(output / (k + ".csv"), data)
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
            part = [
                r for r in pairs if inside(r) and (r["reference"], r["comparison"]) == (a, b)
            ]
            contrasts.append(
                dict(contrast(name, part), bypassed=sum(r["bypassed"] for r in part))
            )
    write(output / "summary.csv", summary)
    write(output / "contrasts.csv", contrasts)
    (output / "traces").mkdir(exist_ok=True)
    files = defaultdict(list)
    for (scene, seed, task, arm), seq in sorted(groups.items()):
        batch = "stress_" if seed in STRESS else ""
        part = "control" if arm not in RULES else "target"
        files[batch + scene + "_" + part].extend(seq)
    for k, rows in files.items():
        write(output / "traces" / (k + ".csv"), rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    audit(args.paths, args.output)
