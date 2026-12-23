"""Verify R214 trajectory budgets, action eligibility and paired flight outcomes."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from benchmarks.flight209 import save_table, summary
from benchmarks.flight210 import diagnose
from benchmarks.flight212 import channels, cutoffs, snapshot_summary
from benchmarks.flight213 import geometry, height_context
from experiments.flight214 import (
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
            assert report["limit_by_span"] and report["center_on_state"]
            assert report["filter_self_loops"] == report["rerank_blend"] == (arm == "r214")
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
                    c_input=start["c_sha256"],
                    c_output=end["c_sha256"],
                    tree_input=start["tree_sha256"],
                    tree_output=end["tree_sha256"],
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


def audit_actions(s, arm):
    # Derive the eligibility mask and the exact weighted proposal from archived rows.
    from namp import ActionBlend

    loops = np.asarray(s["loops"], dtype=bool)
    safe = np.asarray(s["safe"], dtype=bool)
    reps = np.asarray(Flight.actions)
    score = np.asarray(s["post"])
    assert loops.shape == safe.shape == score.shape == (17,)
    eligible = safe & ~loops if arm == "r214" else safe
    np.testing.assert_array_equal(eligible, s["mask"])
    proposal, n = ActionBlend().combine(reps, np.where(eligible, score, -np.inf))
    b = s["blend"]
    assert n == b["contributors"]
    if proposal is not None:
        np.testing.assert_array_equal(proposal, b["action"])
    else:
        assert b["action"] is None
    same = np.all(reps == s["action"], axis=1)
    if same.any():
        j = int(same.argmax())
        assert s["stopped"] == loops[j]
        assert abs(s["executed_score"] - score[j]) < EPS
    if arm == "r214":
        assert s["stopped"] == bool(loops.all()) == b.get("all_stopped", False)
        assert not any(
            tuple(item[1]) in {tuple(a) for a in reps[loops]} for item in s["requests"]
        )
        if eligible.any():
            best = float(score[eligible].max())
            assert s["executed_score"] >= best - EPS
            if b["rejected"]:
                assert s["executed_score"] == best
            else:
                assert b["best_score"] == best
                assert s["executed_score"] == max(best, b["proposal_score"])
                assert b["displaced"] == (tuple(s["action"]) != tuple(proposal))
        else:
            assert not n and (b.get("no_safe_move") or b.get("all_stopped"))
    return dict(
        stopped=int(s["stopped"]),
        all_stopped=int(loops.all()),
        live_alternative=int(s["stopped"] and (safe & ~loops).any()),
        loops=int(loops.sum()),
        blended=int(n > 1),
        rejected=int(b["rejected"]),
        displaced=int(b.get("displaced", False)),
        strictly_better=int(b.get("best_score", 0) > b.get("proposal_score", 0) + EPS),
        continuous=int(not same.any()),
        below_rep=int(eligible.any() and s["executed_score"] < score[eligible].max() - EPS),
        no_safe_move=int(not (safe & ~loops).any() and not loops.all()),
        only_loops_safe=int(safe.any() and not (safe & ~loops).any() and not loops.all()),
    )


def flights(root, banks):
    lost = cutoffs(root)
    rows = []
    for group in GROUPS:
        files = [pack(root, "trials", group, a) for a in ARMS]
        pairs = [(c, t) for c in TEST if stream(c) == group for t in TASKS]
        for (c, t), bundle in zip(pairs, zip(*files, strict=True), strict=True):
            assert len({d["env"] for d in bundle}) == 1
            for arm, d in zip(ARMS, bundle, strict=True):
                row = summary("trials", c, t, arm, d, banks)
                assert not row["over_steps"] and not row["repeat_increments"]
                row.update(diagnose(d))  # Includes physical replay and event checks.
                row.update(height_context(d))
                row.update(
                    cutoff=int((arm, c, t) in lost),
                    timeout=int(d["event"] == 0),
                    upper=int(d["log"][-1]["state"][2] >= 1),
                    lower=int(d["log"][-1]["state"][2] <= -1),
                )
                row["strict"] = row["success"] * (1 - row["cutoff"])
                row["strict_z_min"] = row["z_exit"] * (1 - row["cutoff"])
                row["strict_z_max"] = row["strict_z_min"] + row["cutoff"]
                counts = Counter()
                for s in d["log"]:
                    counts.update(channels(s, arm))
                    counts.update(geometry(s, "centered"))
                    counts.update(audit_actions(s, arm))
                row.update(counts)
                row["pen_loop"] = int(bool(row["z_exit"]) and d["log"][-2]["stopped"])
                row["forced_failure"] = int(
                    bool(row["failed"]) and bool(d["log"][-1]["blend"].get("no_safe_move"))
                )
                rows.append(row)
            for x in rows[-2:]:
                x["both_finished"] = int(not any(r["cutoff"] for r in rows[-2:]))
    assert len(rows) == len(TEST) * len(TASKS) * 2
    assert sum(r["cutoff"] for r in rows) == len(lost)
    save_table(root / "flights.csv", rows)
    return rows


TOTALS = """strict success z_exit upper lower xy_exit attitude_exit failed timeout cutoff
strict_z_min strict_z_max steps calls cpu choices restored_hits roots centered outside
stopped all_stopped live_alternative loops blended rejected displaced strictly_better continuous
below_rep no_safe_move only_loops_safe forced_failure pen_loop unsafe_choice unsafe_with_wind
two_step_safe pen_no_contact pen_root pen_moved pen_fine pen_inherited pen_already_outward
pen_thrust_outward pen_exec_positive coarse_only executed_tag_pos no_contact""".split()


def describe(rows):
    out = []
    for group, task, complete in [
        ("all", "all", False),
        ("all", "all", True),
        *((g, "all", False) for g in GROUPS),
        *(("all", t, False) for t in TASKS),
    ]:
        for arm in ARMS:
            cases = [
                r
                for r in rows
                if r["arm"] == arm
                and group in ("all", r["group"])
                and task in ("all", r["task"])
                and (not complete or r["both_finished"])
            ]
            sums = {k: sum(r[k] for r in cases) for k in TOTALS}
            out.append(
                dict(
                    group=group,
                    task=task,
                    first_complete_only=complete,
                    arm=arm,
                    episodes=len(cases),
                    **sums,
                    avg_calls=sums["calls"] / sums["steps"],
                    avg_cpu=sums["cpu"] / sums["steps"],
                    max_calls=max(r["max_calls"] for r in cases),
                    max_cpu=max(r["max_cpu"] for r in cases),
                )
            )
    return out


def paired(rows):
    rng = np.random.default_rng(214)
    weights = np.zeros((20000, len(TEST)))
    for g in GROUPS:
        ids = [i for i, c in enumerate(TEST) if stream(c) == g]
        weights[:, ids] = rng.multinomial(len(ids), [1 / len(ids)] * len(ids), len(weights))
    index = {(r["seed"], r["task"], r["arm"]): r for r in rows}
    pairs = [tuple(index[c, t, a] for a in ARMS) for c in TEST for t in TASKS]
    out = []
    metrics = (
        "strict",
        "success",
        "z_exit",
        "xy_exit",
        "attitude_exit",
        "timeout",
        "cutoff",
        "failed",
    )
    for complete in (False, True):
        # The complete-case subset may have a different count in each seed.
        keep = np.array([not complete or a["both_finished"] for a, _ in pairs], dtype=bool)
        den = weights @ keep.reshape(len(TEST), -1).sum(axis=1)
        assert np.all(den > 0)
        for key in ("success", "z_exit", "timeout") if complete else metrics:
            values = np.array([[a[key], b[key]] for a, b in pairs])
            x, y = values[keep].T
            assert len(x) == keep.sum()
            delta = y - x
            diff = (values[:, 1] - values[:, 0]) * keep
            assert delta.sum() == diff.sum()
            draws = weights @ diff.reshape(len(TEST), -1).sum(axis=1) / den
            lo, hi = np.quantile(draws, [0.025, 0.975])
            out.append(
                dict(
                    first_complete_only=complete,
                    episodes=len(x),
                    metric=key,
                    control=x.mean(),
                    r214=y.mean(),
                    change=delta.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    added=int((delta == 1).sum()),
                    removed=int((delta == -1).sum()),
                    both=int((x * y).sum()),
                    neither=int(((1 - x) * (1 - y)).sum()),
                )
            )
    return out


def transitions(rows):
    """Mutually exclusive endpoints. Vertical exit takes precedence in joint exits."""

    def endpoint(row):
        for name in ("success", "z_exit", "xy_exit", "attitude_exit", "timeout"):
            if row[name]:
                return name
        raise AssertionError("unclassified endpoint")

    index = {(r["seed"], r["task"], r["arm"]): r for r in rows}
    pairs = [tuple(index[c, t, arm] for arm in ARMS) for c in TEST for t in TASKS]
    out = []
    for complete in (False, True):
        tally = Counter(
            (endpoint(a), endpoint(b)) for a, b in pairs if not complete or a["both_finished"]
        )
        for (src, dst), n in sorted(tally.items()):
            out.append(dict(first_complete_only=complete, control=src, r214=dst, count=n))
    return out


def near_cases(root):
    """Report each of the 32 near trials, including unchanged successes."""
    out = []
    for group in GROUPS:
        files = [pack(root, "trials", group, arm) for arm in ARMS]
        for a, b in zip(*files, strict=True):
            if a["task"] != "near":
                continue
            assert a["env"] == b["env"]
            x, y = a["log"][0], b["log"][0]
            blend = y["blend"]
            goal = Flight(a["seed"], "near").goal

            def nearest(steps):
                return min(np.linalg.norm(s["state"][:3] - goal) for s in steps)

            out.append(
                dict(
                    seed=a["seed"],
                    group=group,
                    control=a["event"],
                    r214=b["event"],
                    control_steps=len(a["log"]),
                    r214_steps=len(b["log"]),
                    old_first=x["action"],
                    proposal=blend["action"],
                    new_first=y["action"],
                    same_proposal=int(x["action"] == blend["action"]),
                    first_changed=int(x["action"] != y["action"]),
                    old_first_stopped=int(x["stopped"]),
                    rejected=int(blend["rejected"]),
                    displaced=int(blend.get("displaced", False)),
                    control_next_displacement=np.linalg.norm(x["state"][:3]),
                    control_nearest=nearest(a["log"]),
                    r214_nearest=nearest(b["log"]),
                    control_score=x["executed_score"],
                    proposal_score=blend.get("proposal_score"),
                    r214_score=y["executed_score"],
                )
            )
    assert len(out) == len(TEST)
    return sorted(out, key=lambda x: x["seed"])


def evaluate(root):
    assert config("control") == config("r214")
    banks = training(root)
    rows = flights(root, banks)
    totals, contrasts = describe(rows), paired(rows)
    for result in contrasts:
        for arm in ARMS:
            summary_row = next(
                r
                for r in totals
                if r["group"] == r["task"] == "all"
                and r["first_complete_only"] == result["first_complete_only"]
                and r["arm"] == arm
            )
            assert result["episodes"] == summary_row["episodes"]
            assert result[arm] == summary_row[result["metric"]] / result["episodes"]
    save_table(root / "summary.csv", totals)
    save_table(root / "paired.csv", contrasts)
    save_table(root / "near.csv", near_cases(root))
    save_table(root / "transitions.csv", transitions(rows))
    print("verified", len(rows), "episodes,", sum(r["steps"] for r in rows), "decisions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="?", default=ROOT)
    evaluate(ap.parse_args().folder)
