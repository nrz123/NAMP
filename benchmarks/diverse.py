"""R148 统一对照、训练接力与配对分支重放。"""

import argparse
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from benchmarks.flight_trials import check_state, verify_csv
from benchmarks.portability import final_score
from experiments.diverse import (
    ARCHIVE,
    CFG,
    TASKS,
    TEST,
    TRAIN,
    donor,
    frozen,
    read,
    source_of,
    transfer,
)
from namp.training import _digest, _save, _summary

BASELINES = {"zero": 0, "greedy": 1, "look3": 3}


def search(env, state, depth):
    """有限时域穷举。无叶端估值，同分取原代表动作表中较早的动作。"""
    best = float("-inf")
    for action in env.actions:
        nxt = env.predict(state, action)
        event = env.event(nxt)
        value = event or env.waypoint_reward(nxt)
        if not event and depth > 1:
            value += env.gamma * search(env, nxt, depth - 1)[0]
        if value > best:
            best, choice = value, action
    return best, choice


def baseline(task, phase, case, *, tasks=TASKS, policy=None):
    env = tasks[task][0](case)
    path = []
    while not env.event(env.s) and env.steps < env.limit:
        if policy is not None:
            action = policy(env)
        else:
            depth = min(BASELINES[phase], env.limit - env.steps)
            action = search(env, env.s, depth)[1] if depth else env.actions[0]
        env.step(action)
        path.append(dict(action=action.tolist(), state=env.s.tolist()))
    return dict(task=task, case=case, phase=phase, path=path, calls=env.calls - env.steps)


def result(task, env):
    event = env.event(env.s)
    assert event or env.steps == env.limit
    if task == "arm":
        return "goal" if event > 0 else "joint_limit" if event else "timeout"
    if not event:
        return "safe"
    if task == "battery":
        return "charge" if not 0.1 <= env.s[0] <= 0.95 else "grid"
    if task == "inventory":
        return "stockout" if env.s[0] < 0 else "overflow"
    return "tilt" if task == "balance" else "temperature"


def training(
    folder, task, *, tasks=TASKS, cases=TRAIN, start=transfer, previous=donor, outcome=result
):
    root = folder / task
    state = read(root / "start.json.gz")
    assert state == start(task)
    source = read(previous(task))
    assert dict(state, identity=source["identity"]) == source
    before = _summary(state)
    for case, r in zip(cases, read(root / "train.json.gz"), strict=True):
        info = r["training"]
        assert info["loaded"] and info["before"] == before
        after = info["after"]
        env = tasks[task][0](case)
        pairs = updates = 0
        for w in r["windows"]:
            pair = w["pair"]
            for s in w["steps"]:
                if pair and env.steps + 1 == pair["step"]:
                    other = final_score(deepcopy(env), pair["alternative_actions"])
                    assert abs(other - pair["baseline"]) < 1e-10
                    pairs += 1
                check_state(env, s)
                assert env.event(env.s) == s["event"]
            if pair:
                actual = final_score(deepcopy(env), pair["extension"])
                assert abs(actual - pair["actual"]) < 1e-10
                assert (pair["actual"] - pair["baseline"]) / 2 == pair["advantage"]
                updates += int(pair["advantage"] != 0)
        assert pairs == sum(bool(w["pair"]) for w in r["windows"])
        assert after["visits"] - before["visits"] == 2 * pairs
        assert after["c_updates"] - before["c_updates"] == updates
        assert after["branches"] - before["branches"] == len(r["windows"])
        assert r["steps"] == env.steps
        yield dict(
            task=task,
            case=case,
            steps=env.steps,
            outcome=outcome(task, env),
            pairs=pairs,
            updates=updates,
            c_before=before["c_updates"],
            c_after=after["c_updates"],
            visits_before=before["visits"],
            visits_after=after["visits"],
            calls=r["calls"],
            pair_calls=r["metrics"].get("pair_calls", 0),
            source=before["state_sha256"],
            end=after["state_sha256"],
        )
        before = after
    assert _summary(read(root / "learner.json.gz")) == before


def check(
    folder, task, phase, case, r, replan, *, tasks=TASKS, controls=BASELINES, classify=result
):
    assert (r["task"], r["phase"], r["case"]) == (task, phase, case)
    env = tasks[task][0](case)
    m = r.get("metrics", {})
    if phase not in controls:
        source = source_of(folder, task, phase)
        assert r["source"] == _digest(read(source))
        if replan:
            assert _digest(r) == _digest(frozen(env, source, task, phase, case))
            env = tasks[task][0](case)
        assert m["direction_searches"] == len(r["path"])
        assert sum(s["iterations"] for s in r["path"]) == m["complete_iterations"]
        assert r["calls"] == CFG.warmup + len(env.actions) + m.get("oracle_samples", 0) + m.get(
            "verification_calls", 0
        ) + m.get("calibration_calls", 0)
        for s in r["path"]:
            assert 0 < len(s["path"]) < CFG.max_scales
            assert (
                CFG.value_iterations
                <= s["iterations"]
                <= CFG.value_iterations + CFG.root_extra_iterations
            )
    for s in r["path"]:
        check_state(env, s)
    outcome = classify(task, env)
    return dict(
        task=task,
        case=case,
        phase=phase,
        success=int(outcome in ("safe", "goal")),
        outcome=outcome,
        steps=env.steps,
        calls=r["calls"],
        tree_hits=m.get("restored_puct_context_hits", 0),
        legacy_hits=m.get("legacy_prior_hits", 0),
    )


def audit(folder, pack, replan):
    train, episodes, pairs, summary = [], [], [], []
    config = folder / "config.json.gz"
    if pack:
        _save(config, asdict(CFG))
    assert read(config) == asdict(CFG)
    for task in TASKS:
        train.extend(training(folder, task))
        both = {}
        for phase in ("before", "after", *BASELINES):
            archive = folder / task / f"{phase}.json.gz"
            if phase in BASELINES:
                batch = [baseline(task, phase, c) for c in TEST]
            elif pack:
                batch = [read(folder / task / f"{phase}_{c}.json.gz") for c in TEST]
            else:
                batch = read(archive)
            if pack and phase not in BASELINES:
                _save(archive, batch)
            for c, r in zip(TEST, batch, strict=True):
                x = check(folder, task, phase, c, r, replan)
                episodes.append(x)
                both[phase, c] = (x["success"], [s["action"] for s in r["path"]])
            block = episodes[-len(TEST) :]
            summary.append(
                dict(
                    task=task,
                    phase=phase,
                    n=len(block),
                    success=sum(x["success"] for x in block),
                    steps=mean(x["steps"] for x in block),
                    calls=mean(x["calls"] for x in block),
                    tree_hits=sum(x["tree_hits"] for x in block),
                )
            )
        for c in TEST:
            hits = {p: both[p, c][0] for p in ("before", "after", *BASELINES)}
            pairs.append(
                dict(
                    task=task,
                    case=c,
                    **hits,
                    actions_changed=int(both["before", c][1] != both["after", c][1]),
                )
            )
        print(task, [x["success"] for x in summary[-5:]], flush=True)
    for key, rows in [
        ("train", train),
        ("episodes", episodes),
        ("pairs", pairs),
        ("summary", summary),
    ]:
        verify_csv(folder, key, rows, pack)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--replan", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack, args.replan)
