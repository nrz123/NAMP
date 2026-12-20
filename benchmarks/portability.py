"""核对统一配置下的训练接力、测试初态、实际状态和配对反馈分支。"""

import argparse
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from benchmarks.flight_trials import check_state, verify_csv
from experiments.portability import ARCHIVE, CFG, TASKS, TEST, TRAIN, evaluate, origin, read
from namp.training import _digest, _save, _summary


def success(env):
    assert env.event(env.s) or env.steps == env.limit
    return int(env.event(env.s) > 0 or (not hasattr(env, "outcome") and not env.event(env.s)))


def feasible(task, case):
    """事后可达性检查。储罐用连续动作区间，平面用九动作参考，飞行不作推断。"""
    env = TASKS[task][0](case)
    if task == "drone":
        return None
    if task == "plane":
        from benchmarks.inertia_exact import values

        return int(max(values(env, env.limit, "bound")[0]) > 0)

    # 两个泵模型中，零控制量对应的实际供水为 0.6。固定相位下，
    # A 罐供水可连续取 [0,1.2]。双罐总液量不受分配动作影响。
    lo = hi = env.s[0]
    state = env.s
    for _ in range(env.limit):
        state = env.transition(state, [0.0])
        delta = state[0] - env.s[0]
        lo, hi = lo + delta - 0.6, hi + delta + 0.6
        if task == "peak":
            lo, hi = max(0, lo), min(3.4, hi)
        else:
            total = state[0] + state[1]
            lo = max(lo, 0, total - env.capacity)
            hi = min(hi, env.capacity, total)
        if hi <= lo:
            return 0
        env.s = state
    return 1


def final_score(env, actions):
    for action in actions:
        assert not env.event(env.s) and env.steps < env.limit
        env.step(action)
    return float(env.event(env.s) or env.score(env.s))


def training(folder, task):
    make, source = TASKS[task]
    old = _summary(read(source))
    for case in TRAIN:
        root = folder / task / str(case)
        r = read(root / "episode.json.gz")
        new = _summary(read(root / "learner.json.gz"))
        assert r["training"]["loaded"] and r["training"]["before"] == old
        assert r["training"]["after"] == new
        env = make(case)
        pairs = changed = 0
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
                changed += int(pair["advantage"] != 0)
        assert pairs == sum(bool(w["pair"]) for w in r["windows"])
        assert new["visits"] - old["visits"] == 2 * pairs
        assert new["c_updates"] - old["c_updates"] == changed
        assert new["branches"] - old["branches"] == len(r["windows"])
        assert r["steps"] == env.steps
        yield dict(
            task=task,
            case=case,
            success=success(env),
            steps=env.steps,
            pairs=pairs,
            updates=changed,
            c_before=old["c_updates"],
            c_after=new["c_updates"],
            visits_before=old["visits"],
            visits_after=new["visits"],
            calls=r["calls"],
            pair_calls=r["metrics"].get("pair_calls", 0),
            source=old["state_sha256"],
            end=new["state_sha256"],
        )
        old = new


def check(folder, task, phase, case, r, replan):
    assert (r["task"], r["phase"], r["case"]) == (task, phase, case)
    assert r["source"] == _digest(read(origin(folder, task, phase)))
    if replan:
        assert _digest(r) == _digest(evaluate(folder, task, phase, case))
    env = TASKS[task][0](case)
    for s in r["path"]:
        assert 0 < len(s["path"]) < CFG.max_scales
        assert (
            CFG.value_iterations
            <= s["iterations"]
            <= CFG.value_iterations + CFG.root_extra_iterations
        )
        check_state(env, s)
    m = r["metrics"]
    assert m["direction_searches"] == env.steps
    assert m["complete_iterations"] == sum(s["iterations"] for s in r["path"])
    assert r["calls"] == CFG.warmup + len(env.actions) + m.get("oracle_samples", 0) + m.get(
        "verification_calls", 0
    )
    return dict(
        task=task,
        phase=phase,
        case=case,
        success=success(env),
        steps=env.steps,
        limit=env.limit,
        score=float(env.score(env.s)),
        calls=r["calls"],
        source=r["source"],
    )


def audit(folder, pack, replan):
    config = folder / "config.json.gz"
    if pack:
        _save(config, asdict(CFG))
    assert read(config) == asdict(CFG)
    train, episodes, pairs = [], [], []
    for task in TASKS:
        train.extend(training(folder, task))
        both = {}
        for phase in ("before", "after"):
            archive = folder / f"{task}_{phase}.json.gz"
            logs = (
                [read(folder / f"{task}_{phase}_{c}.json.gz") for c in TEST]
                if pack
                else read(archive)
            )
            for c, r in zip(TEST, logs, strict=True):
                x = check(folder, task, phase, c, r, replan)
                episodes.append(x)
                both[phase, c] = (
                    x["success"],
                    [s["action"] for s in r["path"]],
                    [s["path"] for s in r["path"]],
                )
            if pack:
                _save(archive, logs)
        for c in TEST:
            b, ab, db = both["before", c]
            a, aa, da = both["after", c]
            pairs.append(
                dict(
                    task=task,
                    case=c,
                    feasible=feasible(task, c),
                    before=b,
                    after=a,
                    actions_changed=int(ab != aa),
                    paths_changed=int(db != da),
                )
            )
        subset = pairs[-len(TEST) :]
        print(
            task,
            {
                k: sum(r[k] for r in subset)
                for k in ("before", "after", "actions_changed", "paths_changed")
            },
        )
    for key, rows in [("train", train), ("episodes", episodes), ("pairs", pairs)]:
        verify_csv(folder, key, rows, pack)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--replan", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack, args.replan)
