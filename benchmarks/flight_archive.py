"""Verify the common R211–R214 training history, budgets and paired record layout."""

import gc

import numpy as np

from benchmarks.flight209 import save_table
from experiments.flight209 import GROUPS
from experiments.hover180 import CAP, read
from experiments.hover181 import LIMIT, stream
from namp.training import _save, _summary
from scenarios.flight203 import TASKS, Flight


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


def _replay(history, start, end, extra_passes, *, allow_idle=False):
    """Check each logged state against the simulator and account for all branches."""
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
            assert 3 <= len(step["paths"]) <= 3 + extra_passes
            assert not e.event(e.s)
            assert np.allclose(e.step(step["action"]), step["state"], atol=1e-10, rtol=0)
        assert e.event(e.s) == rec["event"]
        for pair in w["pairs"]:
            n += len(pair["alt"]["actions"])
            n += sum(len(z[k]["actions"]) for z in pair["repeats"] for k in ("main", "alt"))
        assert len(rec["costs"]) == n
        costs.extend(rec["costs"])
    assert all(0 < a <= CAP and 0 < b <= LIMIT for a, b in costs)
    assert end["branches"] == start["branches"] + len(history)
    assert end["c_updates"] == updates and end["contexts"] == contexts
    assert abs(end["visits"] - visits) < 1e-8
    if allow_idle:
        # Some policies can spend the entire grid budget before a direction
        # choice becomes available. Check both changed and unchanged digests.
        assert (start["c_sha256"] != end["c_sha256"]) == (updates > start["c_updates"])
        changed = contexts > start["contexts"] or visits > start["visits"]
        assert (start["tree_sha256"] != end["tree_sha256"]) == changed
    else:
        assert all(start[key] != end[key] for key in ("c_sha256", "tree_sha256"))
    return costs, updates, visits


def training(root, study, *, probes=False, digests=False, allow_idle=False):
    rows = []
    banks = {}
    for group in GROUPS:
        start = snapshot_summary(study.source / group / "learned.json.gz")
        for arm in study.arms:
            folder = root / arm / group
            report = read(folder / "training.json.gz")
            end = snapshot_summary(folder / "learned.json.gz")
            assert report["end"] == end
            for key, value in study.metadata(arm, group, start).items():
                assert report[key] == value, (group, arm, key)
            history = report["episodes"]
            assert [(e["seed"], e["task"]) for e in history] == study.tasks(group)
            assert not set(study.test).intersection(e["seed"] for e in history)
            costs, updates, visits = _replay(
                history,
                start,
                end,
                study.config(arm).root_extra_iterations,
                allow_idle=allow_idle,
            )
            banks["trials", arm, group] = end["state_sha256"]
            if probes:
                banks["probe", arm, group] = start["state_sha256"]
            fingerprints = {}
            if digests:
                fingerprints = dict(
                    c_input=start["c_sha256"],
                    c_output=end["c_sha256"],
                    tree_input=start["tree_sha256"],
                    tree_output=end["tree_sha256"],
                )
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
                    **fingerprints,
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


def pack(root, phase, group, arm, *, test):
    path = root / "records" / f"{phase}_{group}_{arm}.json.gz"
    if path.exists():
        return read(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [
        read(root / phase / arm / f"{c}_{t}.json.gz")
        for c in test
        if stream(c) == group
        for t in TASKS
    ]
    _save(path, data)
    assert read(path) == data
    return data
