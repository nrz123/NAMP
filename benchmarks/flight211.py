"""Audit R211 ranks at identical roots, paired flights and continued training."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from benchmarks.flight209 import save_table, summary
from benchmarks.flight210 import SOURCES, diagnose, safe_first
from experiments.flight211 import (
    ARMS,
    CAP,
    EXTRA,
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

PHASES = ("probe", "trials")
REASONS = ("preview", "contributor", "unscored_preview", "fallback", "original")


def training(root):
    rows = []
    banks = {}
    for group in GROUPS:
        start = _summary(read(SOURCE / group / "learned.json.gz"))
        for arm in ARMS:
            folder = root / arm / group
            report = read(folder / "training.json.gz")
            end = _summary(read(folder / "learned.json.gz"))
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
                    assert 3 <= len(step["paths"]) <= 3 + EXTRA[arm]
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
            banks["probe", arm, group] = start["state_sha256"]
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


def order(scores, mask):
    # A true failure and a negative regional anchor are ineligible. If every
    # representative fails, fall back to the controller's unmasked argmax.
    ids = [j for j, ok in enumerate(mask) if ok] or list(range(len(mask)))
    return sorted(ids, key=lambda j: -scores[j])


def ranks(s):
    pre, post, mask = s["pre"], s["post"], s["mask"]
    assert len(pre) == len(post) == len(mask) == len(s["inherited"]) == 17
    assert np.isfinite(pre).all() and np.isfinite(post).all()
    a, b = order(pre, mask), order(post, mask)
    high = s["inherited"][a[0]]
    return dict(
        changed=int(a[0] != b[0]),
        strict=int(post[b[0]] - post[a[0]] > 1e-9),
        top3=int(set(a[:3]) != set(b[:3])),
        inherited_best=high,
        displaced=int(high and a[0] != b[0]),
        old_rank=b.index(a[0]) + 1,
        new_rank=a.index(b[0]) + 1,
    )


def metrics(s, arm):
    totals = Counter(ranks(s))
    assert 0 < s["calls"] <= CAP and 0 < s["cpu"] <= LIMIT
    assert s["selected_source"] in SOURCES
    assert 0 <= s["left"] <= 18
    totals[s["selected_source"]] += 1
    totals["pending_end"] += int(s["left"] > 0)
    n = len(s["requests"])
    assert len(s["contacts"]) == len(s["paths"]) == 3 + n and n <= EXTRA[arm]
    totals["extra"] = n
    totals["at_limit"] = int(n == EXTRA[arm])
    totals["probe_miss"] = int(s["contacts"][0][0][0] == 0)
    totals["new_goal"] = int(
        any(z[0] > 0 for lv in s["contacts"][3:] for z in lv)
        and not any(z[0] > 0 for lv in s["contacts"][:3] for z in lv)
    )
    for j, (kind, action, prior, after) in enumerate(s["requests"]):
        assert kind in REASONS and (arm == "control") == (kind == "original")
        assert prior in SOURCES and after in SOURCES
        totals["requested_" + kind] += 1
        if kind in ("preview", "contributor"):
            assert prior == "inherited"
            totals["priority"] += 1
            totals["confirmed"] += int(after == "local")
            totals["absorbed_root"] += int(after != "local" and s["contacts"][3 + j][0][1])
            totals["priority_blend"] += int(action not in Flight.actions)
            if kind == "preview" and not j:
                assert s["preview"] == action
        if prior == "inherited":
            totals["inherited_requests"] += 1
            totals["localized"] += int(after == "local")
    return totals


def paired(root, phase, banks):
    for group in GROUPS:
        data = {arm: pack(root, phase, group, arm) for arm in ARMS}
        keys = [(s, t) for s in TEST if stream(s) == group for t in TASKS]
        assert all(len(d) == len(keys) for d in data.values())
        for i, (seed, task) in enumerate(keys):
            trials = {a: d[i] for a, d in data.items()}
            assert len({d["env"] for d in trials.values()}) == 1
            for arm, d in trials.items():
                assert (d["arm"], d["group"], d["seed"], d["task"]) == (arm, group, seed, task)
                assert d["checkpoint"] == banks[phase, arm, group]
            if phase == "probe":
                starts = [d["log"][0] for d in trials.values()]
                assert all(len(d["log"]) == 1 for d in trials.values())
                for key in ("pre", "mask", "inherited"):
                    assert all(s[key] == starts[0][key] for s in starts)
                assert all(s["paths"][:3] == starts[0]["paths"][:3] for s in starts)
                # Same-state caps must branch only after the shorter schedule ends.
                for s in starts[1:-1]:
                    assert s["requests"] == starts[-1]["requests"][: len(s["requests"])]
            yield seed, task, trials


def probes(root, banks):
    rows = []
    for seed, task, trials in paired(root, "probe", banks):
        for arm, d in trials.items():
            s = d["log"][0]
            m = metrics(s, arm)
            e = Flight(seed, task)
            assert np.allclose(e.step(s["action"]), s["state"], atol=1e-10, rtol=0)
            row = dict(
                arm=arm, group=stream(seed), seed=seed, task=task, **{k: m[k] for k in KEYS}
            )
            row.update(
                cpu=s["cpu"],
                calls=s["calls"],
                base_hit=int(any(z[0] > 0 for levels in s["contacts"][:3] for z in levels)),
                before=order(s["pre"], s["mask"])[0],
                after=order(s["post"], s["mask"])[0],
            )
            for ref in ("control", "p1"):
                r = trials[ref]["log"][0]
                row[ref + "_top_diff"] = int(row["after"] != order(r["post"], r["mask"])[0])
                row[ref + "_action_diff"] = int(
                    np.max(np.abs(np.subtract(s["action"], r["action"]))) > 1e-6
                )
            rows.append(row)
    save_table(root / "probes.csv", rows)
    return rows


KEYS = (
    "changed",
    "strict",
    "top3",
    "inherited_best",
    "displaced",
    "old_rank",
    "new_rank",
    "pending_end",
    "extra",
    "at_limit",
    "priority",
    "confirmed",
    "absorbed_root",
    "priority_blend",
    "inherited_requests",
    "localized",
    "probe_miss",
    "new_goal",
    *SOURCES,
    *["requested_" + k for k in REASONS],
)


def safety_changes(d):
    """Check old and new leaders at the same state and wind, only offline."""
    e = Flight(d["seed"], d["task"])
    gain = loss = compared = 0
    for j, s in enumerate(d["log"]):
        if j + 2 > e.limit:
            continue
        a, b = [order(s[key], s["mask"])[0] for key in ("pre", "post")]
        if a == b:
            continue
        start = d["log"][j - 1]["state"] if j else e.s
        before, after = safe_first(e, start, [e.actions[a], e.actions[b]], e.wind[j])
        compared += 1
        gain += int(after and not before)
        loss += int(before and not after)
    return dict(compared=compared, safer=gain, less_safe=loss)


def flights(root, banks):
    rows = []
    for seed, task, trials in paired(root, "trials", banks):
        for arm, d in trials.items():
            v = summary("trials", seed, task, arm, d, banks)
            assert v["over_steps"] == v["repeat_increments"] == 0
            counts = Counter()
            for s in d["log"]:
                counts.update(metrics(s, arm))
            v.update({k: counts[k] for k in KEYS})
            v.update(
                timeout=int(d["event"] == 0),
                up=int(d["log"][-1]["state"][2] >= 1),
                down=int(d["log"][-1]["state"][2] <= -1),
                first_miss=int(d["log"][0]["contacts"][0][0][0] == 0),
            )
            assert v["z_exit"] == v["up"] + v["down"]
            v.update(diagnose(d))
            v.update(safety_changes(d))
            rows.append(v)
        assert len({r["first_miss"] for r in rows[-len(ARMS) :]}) == 1
    save_table(root / "flights.csv", rows)
    return rows


def summarize(rows, probes_only=False):
    for arm in ARMS:
        group = [v for v in rows if v["arm"] == arm]
        n = len(group)
        total = Counter()
        for v in group:
            total.update({k: v[k] for k in KEYS})
        if probes_only:
            steps = n
            base = {
                k: sum(v[k] for v in group)
                for k in (
                    "calls",
                    "cpu",
                    "base_hit",
                    "control_top_diff",
                    "control_action_diff",
                    "p1_top_diff",
                    "p1_action_diff",
                )
            }
        else:
            steps = sum(v["steps"] for v in group)
            base = {
                k: sum(v[k] for v in group)
                for k in (
                    "success",
                    "failed",
                    "timeout",
                    "z_exit",
                    "up",
                    "down",
                    "xy_exit",
                    "attitude_exit",
                    "fine",
                    "coarse_only",
                    "moved_only",
                    "compared",
                    "safer",
                    "less_safe",
                    "two_step_safe",
                    "unsafe_choice",
                    "unsafe_with_wind",
                    "up_rising",
                    "up_thrust",
                    "up_inherited",
                    "up_inherited_thrust",
                    "above_rising",
                    "above_rising_thrust",
                    "restored_hits",
                    "calls",
                    "cpu",
                )
            }
            base.update(
                success_pct=100 * base["success"] / n,
                z_exit_pct=100 * base["z_exit"] / n,
                calls_step=base["calls"] / steps,
                ms=1000 * base["cpu"] / steps,
                max_calls=max(v["max_calls"] for v in group),
                max_cpu=max(v["max_cpu"] for v in group),
            )
        yield dict(
            arm=arm,
            n=n,
            steps=steps,
            **base,
            **total,
            extra_mean=total["extra"] / steps,
            changed_pct=100 * total["changed"] / steps,
            strict_pct=100 * total["strict"] / steps,
            local_pct=100 * total["local"] / steps,
            inherited_pct=100 * total["inherited"] / steps,
        )


def contrasts(rows):
    # Within each stream, draw seeds and retain their seven tasks and all arms.
    rng = np.random.default_rng(211)
    ix = np.column_stack(
        [rng.choice(np.arange(i, len(TEST), 2), (20000, len(TEST) // 2)) for i in (0, 1)]
    )
    tests = [
        ("all", lambda r: True),
        ("miss", lambda r: r["first_miss"]),
        ("hit", lambda r: not r["first_miss"]),
        ("hard", lambda r: r["task"] in ("still", "cross", "reverse")),
    ]
    tests.extend((t, lambda r, t=t: r["task"] == t) for t in TASKS)
    tests.extend(("stream_" + g, lambda r, g=g: r["group"] == g) for g in GROUPS)
    groups = {a: {(v["seed"], v["task"]): v for v in rows if v["arm"] == a} for a in ARMS}
    for subset, keep in tests:
        keys = [key for key, v in groups["control"].items() if keep(v)]
        if not keys:
            continue
        x = {}
        for arm in ARMS:
            records = [groups[arm][key] for key in keys]
            assert all(keep(v) for v in records)
            x[arm] = np.array(
                [[v["success"], v["z_exit"], v["failed"]] for v in records], dtype=int
            )
        for ref, arm in (
            [("control", a) for a in ARMS[1:]]
            + [("p1", a) for a in ARMS[2:]]
            + [("p3", "p6"), ("p3", "p12"), ("p6", "p12")]
        ):
            delta = x[arm] - x[ref]
            result = dict(
                subset=subset,
                reference=ref,
                arm=arm,
                n=len(keys),
                wins=int(sum(delta[:, 0] > 0)),
                losses=int(sum(delta[:, 0] < 0)),
            )
            by_seed = np.zeros((len(TEST), 4), dtype=int)
            for (seed, _), row in zip(keys, delta, strict=True):
                by_seed[TEST.index(seed)] += (1, *row)
            # Same bootstrap draws for every contrast.
            draws = by_seed[ix].sum(axis=1)
            draws = draws[draws[:, 0] > 0]
            for i, metric in enumerate(("success", "z_exit", "failed")):
                result["ref_" + metric] = int(x[ref][:, i].sum())
                result[metric] = int(x[arm][:, i].sum())
                result[metric + "_pp"] = float(100 * delta[:, i].mean())
                low, high = np.quantile(100 * draws[:, i + 1] / draws[:, 0], [0.025, 0.975])
                result[metric + "_low_pp"] = low
                result[metric + "_high_pp"] = high
            yield result


def verify(root):
    banks = training(root)
    probe = probes(root, banks)
    rows = flights(root, banks)
    assert len(rows) == len(probe) == len(TEST) * len(TASKS) * len(ARMS)
    save_table(root / "probe_summary.csv", list(summarize(probe, True)))
    save_table(root / "summary.csv", list(summarize(rows)))
    save_table(root / "paired.csv", list(contrasts(rows)))
    for v in summarize(rows):
        print(
            v["arm"],
            v["n"],
            v["success"],
            v["z_exit"],
            v["changed_pct"],
            v["calls_step"],
            v["ms"],
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="?", type=Path, default=ROOT)
    verify(ap.parse_args().folder)
