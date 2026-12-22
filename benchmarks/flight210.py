"""Audit R210 sources, budgets, coverage and paired seed-level outcomes."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.flight209 import PHASES, pack, save_table, summary, training
from experiments.flight197 import CONFIG
from experiments.flight210 import ARMS, ROOT, SOURCE, TEST, tasks
from scenarios.flight203 import TASKS, Flight

SOURCES = ("local", "inherited", "anchor", "terminal", "missing")
METRICS = (
    "success",
    "failed",
    "timeout",
    "z_exit",
    "up",
    "down",
    "xy_exit",
    "attitude_exit",
    "steps",
    "calls",
    "cpu",
    "reached",
    "fine",
    "coarse_only",
    "moved_only",
    "first_fine",
    "first_coarse_only",
    "first_moved_only",
    "probe",
    "extra",
    "inherited_only",
    "inherited_cleared",
    "inherited_local",
    "inherited_new_goal",
    "remaining",
    "restored_hits",
    "choices",
    "over_steps",
    "two_step_safe",
    "unsafe_choice",
    "unsafe_with_wind",
    "above_rising",
    "above_rising_thrust",
    "up_rising",
    "up_thrust",
    "up_inherited",
    "up_inherited_thrust",
    *SOURCES,
)


def safe_first(env, state, actions, wind=None):
    """Offline only. An immediate goal or one safe representative continuation suffices."""
    first = env.predict_many([state] * len(actions), actions)
    if wind is not None:
        first[:, 6:9] += wind
    n = len(env.actions)
    after = env.predict_many(
        np.repeat(first, n, axis=0), np.tile(env.actions, (len(actions), 1))
    )
    ok = np.array([env.event(s) >= 0 for s in after]).reshape(len(actions), n).any(axis=1)
    events = np.array([env.event(s) for s in first])
    return (events == 1) | ((events == 0) & ok)


def diagnose(d):
    """Reconstruct the physical flight, then check the penultimate state of z failures."""
    e = Flight(d["seed"], d["task"])
    log = d["log"]
    for s in log:
        assert not e.event(e.s)
        y = e.step(s["action"])
        assert np.allclose(y, s["state"], atol=1e-10, rtol=0)
    assert e.event(e.s) == d["event"]
    out = dict(two_step_safe=0, unsafe_choice=0, unsafe_with_wind=0)
    # Flight203 starts at height zero. No initial state meets the strict test.
    rising = [b for a, b in zip(log, log[1:]) if a["state"][2] > 0 and a["state"][8] > 0]
    out.update(
        above_rising=len(rising),
        above_rising_thrust=sum(s["action"][0] > 1e-8 for s in rising),
        up_rising=0,
        up_thrust=0,
        up_inherited=0,
        up_inherited_thrust=0,
    )
    if abs(e.s[2]) >= 1:
        assert len(log) >= 3
        start = log[-3]["state"]
        if e.s[2] >= 1:
            high = start[2] > 0 and start[8] > 0
            thrust = log[-2]["action"][0] > 1e-8
            inherited = log[-2]["selected_source"] == "inherited"
            out.update(
                up_rising=int(high),
                up_thrust=int(thrust),
                up_inherited=int(inherited),
                up_inherited_thrust=int(high and thrust and inherited),
            )
        acts = [*e.actions, log[-2]["action"]]
        safe = safe_first(e, start, acts)
        wind = safe_first(e, start, acts, e.wind[len(log) - 2])
        out.update(
            two_step_safe=int(any(safe[:-1])),
            unsafe_choice=int(any(safe[:-1]) and not safe[-1]),
            unsafe_with_wind=int(any(wind[:-1]) and not wind[-1]),
        )
    return out


def records(root, phase, banks):
    archive = {t: pack(root, phase, t, TEST) for t in TASKS}
    assert all(len(a) == len(TEST) for a in archive.values())
    for i, c in enumerate(TEST):
        for t in TASKS:
            pair = archive[t][i]
            assert set(pair) == set(ARMS)
            assert len({d["env"] for d in pair.values()}) == 1
            rows = []
            for arm in ARMS:
                d = pair[arm]
                v = summary(phase, c, t, arm, d, banks)
                assert v["over_steps"] == v["repeat_increments"] == 0
                sources = Counter()
                log = d["log"]
                for s in log:
                    assert s["selected_source"] in SOURCES
                    sources[s["selected_source"]] += 1
                    assert 0 <= s["absent"] <= s["pending"] <= 18 and 0 <= s["left"] <= 18
                    assert len(s["contacts"]) == CONFIG.value_iterations + s["extra"]
                    assert s["extra"] == int(s["pending"] > 0)
                    assert s["inherited_only"] == int(s["pending"] > 0 and s["absent"] == 0)
                    if arm == "r209":
                        assert s["pending"] == s["absent"]
                v.update({k: sources[k] for k in SOURCES})
                # Only decisions that R210 extended despite having numerical values
                # for every live root successor. This is a within-run diagnostic.
                more = [s for s in log if s["inherited_only"]]
                acquired = 0
                for s in more:
                    seen = [any(stage[0] > 0 for stage in levels) for levels in s["contacts"]]
                    acquired += int(seen[-1] and not any(seen[:-1]))
                v.update(
                    up=int(log[-1]["state"][2] >= 1),
                    down=int(log[-1]["state"][2] <= -1),
                    timeout=int(d["event"] == 0),
                    probe=int(log[0]["contacts"][0][0][0] > 0),
                    extra=sum(s["extra"] for s in log),
                    inherited_only=len(more),
                    inherited_cleared=sum(s["left"] == 0 for s in more),
                    inherited_local=sum(s["selected_source"] == "local" for s in more),
                    inherited_new_goal=acquired,
                    remaining=sum(s["left"] > 0 for s in log),
                )
                assert v["up"] + v["down"] == v["z_exit"]
                v.update(diagnose(d))
                rows.append(v)
            yield tuple(rows)


def draws():
    rng = np.random.default_rng(210)
    return np.column_stack(
        [rng.choice(np.arange(i, len(TEST), 2), (20000, len(TEST) // 2)) for i in (0, 1)]
    )


def compare(pairs, label, ix):
    by_seed = np.zeros((len(TEST), 4), dtype=int)
    wins = losses = 0
    for a, b in pairs:
        assert (a["seed"], a["task"]) == (b["seed"], b["task"])
        delta = b["success"] - a["success"]
        wins += int(delta > 0)
        losses += int(delta < 0)
        by_seed[TEST.index(a["seed"])] += (
            1,
            delta,
            b["failed"] - a["failed"],
            b["z_exit"] - a["z_exit"],
        )
    out = dict(phase=pairs[0][0]["phase"], subset=label, n=len(pairs), wins=wins, losses=losses)
    # Keep all seven tasks of a drawn seed together, including subgroup membership.
    reps = by_seed[ix].sum(axis=1)
    reps = reps[reps[:, 0] > 0]
    for j, key in enumerate(("success", "failed", "z_exit"), 1):
        diff = 100 * by_seed[:, j].sum() / len(pairs)
        ci = np.quantile(100 * reps[:, j] / reps[:, 0], [0.025, 0.975])
        out[key + "_pp"] = diff
        out[key + "_low_pp"], out[key + "_high_pp"] = ci
    for arm, group in zip(ARMS, zip(*pairs), strict=True):
        assert all(x["arm"] == arm for x in group)
        total = {k: sum(v[k] for v in group) for k in METRICS}
        total["ms"] = 1000 * total["cpu"] / total["steps"]
        total["calls_step"] = total["calls"] / total["steps"]
        total["max_calls"] = max(v["max_calls"] for v in group)
        total["max_cpu"] = max(v["max_cpu"] for v in group)
        out.update({arm + "_" + k: v for k, v in total.items()})
    return out


def subsets(a, b):
    yield "all"
    yield a["task"]
    yield "stream_" + a["group"]
    if a["task"] in ("still", "cross", "reverse"):
        yield "still_cross_reverse"
    if a["probe"] == b["probe"]:
        yield "probe_hit" if a["probe"] else "probe_miss"
    else:
        yield "probe_diff"
    if a["first_fine"] == b["first_fine"]:
        yield "both_fine" if a["first_fine"] else "neither_fine"
    else:
        yield "fine_diff"


def report(pairs):
    ix = draws()
    groups = {}
    for pair in pairs:
        for name in subsets(*pair):
            groups.setdefault(name, []).append(pair)
    return [compare(g, name, ix) for name, g in groups.items()]


def verify(root):
    banks = training(root, source=SOURCE, arms=ARMS, schedule=tasks, test=TEST)
    rows = []
    output = []
    first = {}
    for phase in PHASES:
        pairs = list(records(root, phase, banks))
        for pair in pairs:
            for v in pair:
                key = v["seed"], v["task"], v["arm"]
                assert first.setdefault(key, v["probe"]) == v["probe"]
                rows.append(v)
        results = report(pairs)
        output.extend(results)
        print(
            phase,
            [
                (
                    r["subset"],
                    r["n"],
                    r["r209_success"],
                    r["r210_success"],
                    r["r209_failed"],
                    r["r210_failed"],
                )
                for r in results
            ],
        )
    save_table(root / "flights.csv", rows)
    save_table(root / "paired.csv", output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="?", type=Path, default=ROOT)
    verify(ap.parse_args().folder)
