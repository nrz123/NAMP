"""Re-integrate the controlled flights and audit frozen first-decision traces."""

from collections import Counter, defaultdict

import numpy as np

from benchmarks.flight197_verify import costs
from benchmarks.flight202_cases import audit
from benchmarks.flight204_motion import fixed_record, inspect, projected
from benchmarks.flight204_span import depths
from experiments.flight197_run import flags
from experiments.flight203 import ROOT as PREV
from experiments.flight204_fixed import FIXED
from experiments.flight204_run import ARMS
from experiments.hover180 import read
from experiments.hover181 import stream
from namp.coordinates import FineFrame
from namp.training import _save
from scenarios.flight203 import TASKS, Flight


def history(c):
    records = read(PREV / "trials" / f"{c - 1000}.json.gz")
    count = Counter()
    for task, bank in records.items():
        f = bank["post"]
        axis = int(np.argmax(abs(Flight(c - 1000, task).goal)))
        local = Counter()
        for levels in f["initial"]:
            for a, b in zip(levels, levels[1:]):
                if not np.all(np.subtract(b["exp"][-1], a["exp"][-1]) == 1):
                    continue
                local.update(projected(a, b, axis))
                local["blocked"] += int(b["root_code"] == -1)
        count.update(local)
        count["starts"] += int(bool(local))
    return count


def replay(e, f, base, digest, cache):
    arm = f["arm"]
    assert f["checkpoint"] == digest and f["frame"] == base["frame"]
    assert f["initial"][0][0] == base["initial"][0][0]
    if arm not in ("pre", "fine"):
        assert f["initial"][0][1]["exp"] == base["initial"][0][1]["exp"]
    log = f["log"]
    costs(*f["cost"])
    assert f["cost"][0] == log[0]["calls"]
    horizon, total, twice = inspect(e, FineFrame(*f["frame"]), f, cache)
    by_depth = defaultdict(Counter)
    for levels in f["initial"]:
        for j, stats in depths(e, FineFrame(*f["frame"]), levels, cache):
            by_depth[j].update(stats)
    stats = Counter()
    for r in log:
        assert not e.event(e.s) and e.steps < e.limit and np.max(np.abs(r["action"])) <= 1
        costs(r["calls"], r["cpu"])
        assert r["calls"] >= 17 * r["sources"] + (57 if e.steps == 0 else 0)
        assert len(r["q"]) == 17 and np.isfinite(r["q"]).all()
        stats.update(audit(r, "fine" if arm == "fine" else "fixed"))
        stats.update(flags(r))
        e.step(r["action"])
        assert np.array_equal(e.s, r["state"])
        if e.steps == min(4, len(log)):
            progress = e.distance - np.linalg.norm(e.goal - e.s[:3])
    assert (e.event(e.s) or e.steps == e.limit) and e.event(e.s) == f["event"]
    row = dict(
        seed=e.seed,
        task=e.task,
        arm=arm,
        steps=e.steps,
        success=int(f["event"] == 1),
        unsafe=int(f["event"] == -1),
        timeout=int(f["event"] == 0),
        progress4=progress,
        miss=int(not flags(log[0])["fine"]),
        initial_strict=int(flags(log[0])["strict"]),
        strict=stats["strict"],
        extra=stats["extra"],
        passes=stats["passes"],
        expansions=stats["expansions"],
        calls=sum(r["calls"] for r in log),
        cpu=sum(r["cpu"] for r in log),
        max_calls=max(r["calls"] for r in log),
        max_cpu=max(r["cpu"] for r in log),
        **horizon,
        blocked=int(total["blocked"] > 0),
        mixed_stop=int(total["stop_alt"] > 0),
        inferred=int(total["uses"] > 0),
        aac=int(total["aac"] > 0),
        uniform=int(twice["pairs"] > 0),
        action=log[0]["action"],
    )
    return row, total, twice, by_depth


def check_fixed(e, base, controls, cache):
    assert set(controls) == set(FIXED)
    frame = FineFrame(*base["frame"])
    outcomes = {}
    for arm in FIXED:
        x = controls[arm]
        assert (x["seed"], x["task"], x["arm"], x["checkpoint"]) == (
            e.seed,
            e.task,
            arm,
            base["checkpoint"],
        )
        a, b = x["levels"]
        assert a == base["initial"][0][0] and b["exp"][-1] == [1] * 12
        costs(*x["cost"])
        outcomes[arm] = fixed_record(e, frame, a, b, cache, arm)
    assert len({z["aac"] for z in outcomes.values()}) == 1
    key = outcomes["root_mask"]
    if not key["aac"]:
        return outcomes, None
    detail = dict(
        seed=e.seed,
        task=e.task,
        start_failure=key["center_neg"],
        **{
            k: key[k]
            for k in (
                "target_failure",
                "target_tilt",
                "still_aac",
                "wind_safe",
                "wind_at_C",
                "wind_aac",
            )
        },
    )
    for arm, z in outcomes.items():
        upper = controls[arm]["levels"][1]
        detail[arm + "_match"] = z["match"]
        detail[arm + "_event"] = upper["modal"][0][1] if upper["modal"] else "blocked"
    return outcomes, detail


def block(spec):
    root, raw, c, keys = spec
    path = root / "trials" / f"{c}.json.gz"
    if raw:
        _save(
            path,
            {
                t: {a: read(raw / f"{c}_{t}_{a}.json.gz") for a in (*ARMS, "fixed")}
                for t in TASKS
            },
        )
    data = read(path)
    assert set(data) == set(TASKS)
    rows = defaultdict(list)
    totals = defaultdict(Counter)
    spans = defaultdict(Counter)
    totals["history", "uniform"].update(history(c))
    for task in TASKS:
        group = data[task]
        assert set(group) == set((*ARMS, "fixed"))
        bank = stream(c)
        costs_by_arm = []
        cache = {}
        outcomes, detail = check_fixed(Flight(c, task), group["pre"], group["fixed"], cache)
        if detail:
            rows["patterns"].append(detail)
        for arm, z in outcomes.items():
            for j, stats in depths(
                Flight(c, task),
                FineFrame(*group["pre"]["frame"]),
                group["fixed"][arm]["levels"],
                cache,
            ):
                spans[arm, "fixed"].update(stats)
            totals[arm, "fixed"].update(z)
            costs_by_arm.append(group["fixed"][arm]["cost"])
        for arm in ARMS:
            f = group[arm]
            assert (f["seed"], f["task"], f["arm"]) == (c, task, arm)
            row, total, twice, by_depth = replay(
                Flight(c, task), f, group["base"], keys[bank, arm == "pre"], cache
            )
            rows["flights"].append(row)
            for j, stats in by_depth.items():
                spans[arm, str(j)].update(stats)
            totals[arm, "adaptive"].update(total)
            totals[arm, "uniform"].update(twice)
            costs_by_arm.append(f["cost"])
        rows["audit_cost"].append(
            dict(
                seed=c,
                task=task,
                decisions=len(costs_by_arm),
                calls=sum(x[0] for x in costs_by_arm),
                cpu=sum(x[1] for x in costs_by_arm),
                max_calls=max(x[0] for x in costs_by_arm),
                max_cpu=max(x[1] for x in costs_by_arm),
            )
        )
    return rows, totals, spans
