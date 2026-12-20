"""R154 同状态评分审计。可达性标签只在冻结轨迹之后计算。"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from benchmarks.adaptive import validate_episode, validate_training
from benchmarks.flight_trials import check_state, verify_csv
from benchmarks.horizon_lp import feasible
from benchmarks.horizon_witness import solve
from benchmarks.preview import stored
from experiments.diverse import _save, read
from experiments.risk import (
    ARCHIVE,
    CFG,
    METHODS,
    PREVIOUS,
    STREAMS,
    TASKS,
    TEST,
    cases,
    configuration,
    donor,
    frozen,
    transfer,
)
from namp.calibration import physical_prefix
from scenarios.bounded import HIGH, LOW

SPECS = {phase: (g, name, configuration(phase)) for phase, (g, name) in METHODS.items()}


def control(make, c, guard):
    """相同两步物理前缀及可选边界，不用搜索、学习器或可达性标签。"""
    env = make(c)
    while env.steps < env.limit and not env.event(env.s):
        remaining = env.limit - env.steps
        values, _ = physical_prefix(env, env.s, env.actions, env.gamma, remaining)
        if guard:
            _, bounds = env.failure_bounds(
                env.actions, min(remaining, CFG.guard_horizon), env.gamma
            )
            values = np.minimum(values, bounds)
        env.step(env.actions[values.argmax()])
    return int(not env.event(env.s))


def label_case(t, c):
    make = TASKS[t][0]
    env = make(c)
    assert env.training_identity()["calibration"] == "two-step-residual-v1"
    assert env.look == 6 and env.gamma == 0.97 and CFG.layer_decay in (None, env.gamma)
    # 任意越界的整段折扣回报为负，所有安全通过的回报为正。
    assert HIGH * sum(env.gamma**i for i in range(1, env.limit)) < env.gamma**env.limit
    possible = feasible(env, env.s, env.limit)
    witness = solve(env)
    if witness is not None:
        assert possible
        for u in witness:
            assert not env.event(env.step([u]))
        assert env.steps == env.limit
    return dict(
        task=t,
        case=c,
        split="test" if c in TEST else "replay",
        feasible=int(possible),
        grid_feasible=int(witness is not None),
        look2=control(make, c, False),
        look2_guard=control(make, c, True),
    )


def return_bounds(env, action, left):
    """固定首动作，在剩余时域内用连续可行性求最长安全前缀。
    返回最优物理折扣回报的上下界和首次不可避免的失效时距。0 表示全程可行。
    """
    state = env.predict(env.s, action)
    if feasible(env, state, left):
        safe = left + 1
        failure = 0
    else:
        # 0 步必定安全，含首动作的 left+1 步已知不可行。
        safe, failure = 0, left + 1
        while failure - safe > 1:
            mid = (safe + failure) // 2
            if feasible(env, state, mid - 1):
                safe = mid
            else:
                failure = mid
    mass = sum(env.gamma**k for k in range(1, safe + 1))
    terminal = env.gamma**failure if failure else 0
    return LOW * mass - terminal, HIGH * mass - terminal, failure


def gaps(t, c, step, beams, lower, upper):
    """仅对未校准的同状态价值估计计算偏差下界。两步排序分没有全程回报量纲。"""
    row = dict(task=t, case=c, step=step)
    for name in ("old_raw", "raw", "adjusted", "bounded"):
        q = beams[name]
        for kind, gap in [("high", q - upper), ("low", lower - q)]:
            row[name + "_" + kind] = round(float(np.maximum(0, gap).sum()), 10)
    return row


def compare(t, c, original, before, errors):
    """共同前缀包含首次分叉决策。每条轨迹仅统计尚有安全解时的状态。"""
    env = TASKS[t][0](c)
    common = True
    for step, s in enumerate(before["path"], 1):
        left = env.limit - step
        if not feasible(env, env.s, left + 1):
            break
        lower, upper, forced = np.array([return_bounds(env, u, left) for u in env.actions]).T
        labels = forced == 0
        assert np.all((upper < 0) == ~labels) and np.all((lower > 0) == labels)
        n = len(labels)
        risk = s["risk"]
        beams = {k: np.asarray(risk[k][:n]) for k in ("adjusted", "bounded", "unguarded")}
        beams.update(raw=np.array(s["raw"]), score=np.array(s["score"]))
        times, bounds = env.failure_bounds(
            env.actions, min(left + 1, CFG.guard_horizon), env.gamma
        )
        assert not np.any((times > 0) & (labels | (times < forced)))
        np.testing.assert_array_equal(times, risk["horizon"][:n])
        np.testing.assert_allclose(
            beams["adjusted"],
            beams["raw"] - CFG.risk_weight * np.array(risk["std"][:n]),
            atol=1e-12,
        )
        for key, src in (("bounded", "adjusted"), ("score", "unguarded")):
            np.testing.assert_allclose(beams[key], np.minimum(beams[src], bounds), atol=1e-12)
        row = dict(
            task=t,
            case=c,
            step=step,
            common=int(common),
            viable=int(sum(labels)),
            mixed=int(labels.any() and not labels.all()),
            bounded=int(sum(times > 0)),
            long=int(sum(times >= 10)),
            forced_long=int(sum(forced >= 10)),
        )
        if common:
            old = original["path"][step - 1]
            beams.update(old_raw=np.array(old["raw"]), old_score=np.array(old["score"]))
            errors.append(gaps(t, c, step, beams, lower, upper))
        for key in ("old_raw", "old_score", "raw", "adjusted", "bounded", "unguarded", "score"):
            q = beams.get(key)
            row[key + "_over"] = int(np.sum(~labels & (q >= 0))) if q is not None else None
            row[key + "_under"] = int(np.sum(labels & (q <= 0))) if q is not None else None
            row[key + "_top"] = int(labels[np.argmax(q)]) if q is not None else None
        yield row
        check_state(env, s)
        if common:
            common = old["action"] == s["action"]
            if common:
                assert old["state"] == s["state"]


def audit(folder, pack, replan=False):
    config = folder / "config.json.gz"
    if pack:
        _save(config, asdict(CFG))
    assert read(config) == asdict(CFG)
    assert asdict(configuration("original")) == read(PREVIOUS / "config.json.gz")
    train, episodes, pairs, roots, errors = [], [], [], [], []
    for t in TASKS:
        for g in STREAMS:
            train.extend(
                validate_training(
                    folder,
                    t,
                    g,
                    tasks=TASKS,
                    streams=STREAMS,
                    source=donor,
                    initial=transfer,
                    cfg=CFG,
                )
            )
        logs = {
            phase: stored(folder / g, t, phase, cases(t), pack)
            for phase, (g, _) in METHODS.items()
        }
        for i, c in enumerate(cases(t)):
            label = label_case(t, c)
            for phase, batch in logs.items():
                r = batch[i]
                row = validate_episode(
                    folder,
                    t,
                    c,
                    phase,
                    r,
                    label,
                    replan,
                    tasks=TASKS,
                    methods=SPECS,
                    run=frozen,
                )
                m = r["metrics"]
                assert m["calibration_calls"] > 0
                for name in (
                    "bound_checks",
                    "bounded_actions",
                    "bound_changes",
                    "soft_transfers",
                    "opposite_transfers",
                    "gain_sum",
                ):
                    row[name] = m.get(name, 0)
                if phase != "original":
                    assert row["bound_checks"] == sum(
                        len(s["risk"]["horizon"]) for s in r["path"]
                    )
                    assert row["soft_transfers"] > 0
                label[phase] = row["success"]
                episodes.append(row)
            pairs.append(label)
            if c in TEST:
                roots.extend(compare(t, c, logs["original"][i], logs["before"][i], errors))
        print(
            t,
            [
                sum(r[k] for r in pairs if r["task"] == t and r["split"] == "test")
                for k in ("feasible", "grid_feasible", "look2", "look2_guard", *METHODS)
            ],
            flush=True,
        )
    for name, rows in [
        ("train", train),
        ("episodes", episodes),
        ("pairs", pairs),
        ("prefix", roots),
        ("gaps", errors),
    ]:
        verify_csv(folder, name, rows, pack)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--replan", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack, args.replan)
