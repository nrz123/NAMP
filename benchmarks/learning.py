"""独立回放 R155。精确动态规划与轨迹评分不向训练或规划提供标签。"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix

from benchmarks.adaptive import validate_training
from benchmarks.diverse import search
from benchmarks.flight_trials import check_state, verify_csv
from benchmarks.portability import final_score
from benchmarks.preview import stored
from experiments.diverse import _save, read
from experiments.learning import (
    ARCHIVE,
    CFG,
    PHASES,
    STREAMS,
    TASKS,
    TEST,
    donor,
    frozen,
    transfer,
)
from experiments.probes import PREFERENCE, PROBES, estimate, preference
from namp.attention import AttentionPriorC
from namp.training import _digest
from scenarios.shocks import Buffer


def exact():
    """五档覆盖所有可实现的调档量。每个状态沿三种扰动求期望，再对动作取最大。"""
    env = Buffer(0)
    X, Y = env.bounds
    table = {}
    for t in reversed(range(env.limit)):
        for x in range(-X, X + 1):
            for y in range(-Y, Y + 1):
                q = np.zeros(len(env.actions))
                for i, (u,) in enumerate(env.actions):
                    for z, p in zip(env.shocks, env.probabilities, strict=True):
                        s = (*env.advance(x, y, t, u, z), t + 1)
                        event = env.event(s)
                        reward = event or env.waypoint_reward(s)
                        if not event and t + 1 < env.limit:
                            reward += max(table[s])
                        q[i] += p * env.gamma * reward
                table[x, y, t] = q
    return table


def packed(folder, name, ids, pack):
    target = folder / f"{name}.json.gz"
    if pack:
        _save(target, [read(folder / f"{name}_{i}.json.gz") for i in ids])
    return read(target)


def error_stats(q, truth):
    diff = q - truth
    return dict(
        high=np.maximum(diff, 0).mean(),
        low=np.maximum(-diff, 0).mean(),
        mae=abs(diff).mean(),
        over=int(sum((q >= 0) & (truth < 0))),
        under=int(sum((q <= 0) & (truth > 0))),
        regret=truth.max() - truth[q.argmax()],
    )


def audit_values(folder, pack, replan, *, modes=("base", "cross"), run=estimate, truth=None):
    truth = exact() if truth is None else truth
    src = _digest(read(folder / "a/buffer/start.json.gz"))
    logs = packed(folder, "value", range(len(PROBES)), pack)
    for state, r in zip(PROBES, logs, strict=True):
        assert tuple(r["state"]) == state and r["source"] == src
        if replan:
            assert _digest(run(folder, state)) == _digest(r)
        ref = truth[state]
        for mode in modes:
            s = r[mode]
            q = np.array(s["q"])
            if mode == "base":
                np.testing.assert_array_equal(q, s["fit"])
            elif mode == "cross":
                assert np.all(q <= s["fit"])
            row = error_stats(q, ref)
            v = s["v"] - ref.max()
            yield dict(
                x=state[0],
                y=state[1],
                time=state[2],
                mode=mode,
                negative=int(sum(ref < 0)),
                **row,
                v_high=max(0.0, v),
                v_low=max(0.0, -v),
                v_abs=abs(v),
            )


@torch.no_grad()
def audit_preferences(folder, pack, replan):
    """相同的方向对、相同的输入，分别用两条流训练前后的 C 输出打分。"""
    ids = [(t, c) for c in PREFERENCE for t in TASKS]
    logs = packed(folder, "preference", [f"{t}_{c}" for t, c in ids], pack)
    networks = {}
    for (t, c), r in zip(ids, logs, strict=True):
        make = TASKS[t][0]
        assert (r["task"], r["case"]) == (t, c)
        assert r["source"] == _digest(read(folder / "a" / t / "start.json.gz"))
        if replan:
            assert _digest(preference(folder, t, c)) == _digest(r)
        for key, value in [("actions", "score"), ("alternative", "baseline")]:
            env = make(c)
            assert final_score(env, r[key]) == r[value]
            assert env.steps == CFG.window or env.event(env.s)
        advantage = (r["score"] - r["baseline"]) / 2
        difference = np.subtract(r["target"], r["other"])
        for g in STREAMS:
            row = dict(task=t, case=c, stream=g, level=r["level"], advantage=advantage)
            for phase, name in PHASES.items():
                key = (t, g, phase)
                if key not in networks:
                    net = AttentionPriorC(3, CFG.c_window, CFG.seed)
                    net.restore_weights(read(folder / g / t / f"{name}.json.gz")["weights"])
                    networks[key] = net
                logits = networks[key](csr_matrix(r["matrix"]), heads=torch.tensor(r["heads"]))
                margin = float(logits.numpy() @ difference)
                row[phase + "_margin"] = round(margin, 10)
                row[phase + "_correct"] = (
                    float(margin * advantage > 0) + 0.5 * (margin == 0) if advantage else None
                )
                row[phase + "_loss"] = (
                    round(np.logaddexp(0, -np.sign(advantage) * margin), 10)
                    if advantage
                    else None
                )
            yield row


def status(t, env):
    assert env.event(env.s) or env.steps == env.limit
    return "failed" if env.event(env.s) else "safe"


def value(env, s):
    return env.gamma**env.steps * (env.event(s) or env.waypoint_reward(s))


def control(t, c, depth, *, tasks=TASKS):
    env = tasks[t][0](c)
    total = 0.0
    while env.steps < env.limit and not env.event(env.s):
        _, action = search(env, env.s, min(depth, env.limit - env.steps))
        total += value(env, env.step(action))
    return dict(
        task=t,
        case=c,
        depth=depth,
        success=int(status(t, env) == "safe"),
        steps=env.steps,
        discounted=total,
        calls=env.calls - env.steps,
    )


def reference(truth, c):
    """离线随机动态规划策略。只按当前状态查期望，执行时才接收本步冲击。"""
    env = Buffer(c)
    start = max(truth[tuple(env.s)])
    total = 0.0
    while env.steps < env.limit and not env.event(env.s):
        q = truth[tuple(env.s)]
        total += value(env, env.step(env.actions[q.argmax()]))
    return dict(
        case=c,
        expected=start,
        discounted=total,
        steps=env.steps,
        success=int(status("buffer", env) == "safe"),
    )


def regret(env, step, truth):
    # 连续拟合候选也会落到五档之一。动作损失按相同调档命令的真实期望值计算。
    ref = truth[tuple(env.s)]
    a = round(2 * step["action"][0])
    idx = next(i for i, (u,) in enumerate(env.actions) if round(2 * u) == a)
    return ref.max() - ref[idx]


def trace_buffer(folder, truth):
    for g in STREAMS:
        for phase in PHASES:
            batch = read(folder / g / "buffer" / f"{phase}.json.gz")
            for r in batch:
                env = Buffer(r["case"])
                for s in r["path"]:
                    ref = truth[tuple(env.s)]
                    yield dict(
                        stream=g,
                        phase=phase,
                        case=r["case"],
                        step=env.steps + 1,
                        stock=env.s[0],
                        rate=env.s[1],
                        action=s["action"][0],
                        best=ref.max(),
                        executed_loss=regret(env, s, truth),
                        selected_score_loss=ref.max() - ref[np.argmax(s["score"])],
                        **error_stats(np.array(s["q"]), ref),
                    )
                    check_state(env, s)


def replay(folder, t, g, c, phase, r, replan, truth, *, tasks=TASKS, cfg=CFG, run=frozen):
    src = folder / g / t / f"{PHASES[phase]}.json.gz"
    assert (r["task"], r["stream"], r["case"], r["phase"]) == (t, g, c, phase)
    assert r["source"] == _digest(read(src))
    if replan:
        assert _digest(r) == _digest(run(t, c, g, phase, src))
    env = tasks[t][0](c)
    m = r["metrics"]
    total = 0.0
    rounds = changes = priors = 0
    errors = []
    for s in r["path"]:
        ps = s["paths"]
        assert (
            cfg.value_iterations <= len(ps) <= cfg.value_iterations + cfg.root_extra_iterations
        )
        assert all(0 < len(p) < cfg.max_scales for p in ps)
        rounds += len(ps)
        changes += sum(a != b for a, b in zip(ps, ps[1:]))
        priors += sum(map(len, ps))
        q = np.array(s["q"])
        if not hasattr(cfg, "rank_scale"):
            assert np.all(q <= s["fit"])
        np.testing.assert_allclose(
            s["score"],
            q - env.gamma * np.array(s["missing"]) - cfg.risk_weight * np.array(s["std"]),
            rtol=0,
            atol=1e-12,
        )
        if t == "buffer":
            ref = truth[tuple(env.s)]
            errors.append(error_stats(q, ref))
        check_state(env, s)
        total += value(env, env.s)
    assert rounds == m["complete_iterations"] == m["direction_searches"]
    assert changes == m.get("path_changes", 0) and priors == m["prior_calls"]
    assert all(
        not m.get(k) for k in ("bound_checks", "calibration_calls", "verification_calls")
    )
    assert r["calls"] == cfg.warmup + len(env.actions) + m["oracle_samples"]
    return dict(
        task=t,
        stream=g,
        case=c,
        phase=phase,
        success=int(status(t, env) == "safe"),
        steps=env.steps,
        discounted=total,
        calls=r["calls"],
        iterations=rounds,
        priors=priors,
        changes=changes,
        tree_hits=m.get("restored_puct_context_hits", 0),
        transfers=m.get("soft_transfers", 0),
        q_mae=np.mean([x["mae"] for x in errors]) if errors else None,
    )


def paired_summary(pairs, *, tasks=TASKS, tests=TEST):
    """按初态种子整组重采样。两条训练流共享测试初态，不能把它们当成独立样本。"""
    draws = np.random.default_rng(155).integers(0, len(tests), (10000, len(tests)))
    for task in (*tasks, "all"):
        rows = [r for r in pairs if task == "all" or r["task"] == task]
        for metric in ("return_delta", "success_delta"):
            by_seed = [np.mean([r[metric] for r in rows if r["case"] == c]) for c in tests]
            boot = np.array(by_seed)[draws].mean(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            yield dict(
                task=task,
                metric=metric,
                delta=round(float(np.mean(by_seed)), 10),
                lo=round(float(lo), 10),
                hi=round(float(hi), 10),
                wins=sum(r[metric] > 0 for r in rows),
                losses=sum(r[metric] < 0 for r in rows),
                ties=sum(r[metric] == 0 for r in rows),
            )


def audit(folder, pack, replan=False):
    assert read(folder / "config.json.gz") == asdict(CFG)
    train, episodes, pairs, controls = [], [], [], []
    truth = exact()
    for t in TASKS:
        for c in TEST:
            controls.extend(control(t, c, h) for h in (1, 3))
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
                    outcome=status,
                )
            )
            logs = {k: stored(folder / g, t, k, TEST, pack) for k in PHASES}
            for i, c in enumerate(TEST):
                before, after = [
                    replay(folder, t, g, c, k, logs[k][i], replan, truth) for k in PHASES
                ]
                episodes.extend((before, after))
                paths = [logs[k][i]["path"] for k in PHASES]
                diff = next(
                    (
                        j
                        for j, (a, b) in enumerate(zip(*paths), 1)
                        if a["action"] != b["action"]
                    ),
                    None,
                )
                pairs.append(
                    dict(
                        task=t,
                        case=c,
                        stream=g,
                        first_changed=diff,
                        before=before["success"],
                        after=after["success"],
                        success_delta=after["success"] - before["success"],
                        return_delta=after["discounted"] - before["discounted"],
                        step_delta=after["steps"] - before["steps"],
                        call_delta=after["calls"] - before["calls"],
                    )
                )
            sub = pairs[-len(TEST) :]
            print(
                t,
                g,
                [sum(x[k] for x in sub) for k in ("before", "after", "return_delta")],
                flush=True,
            )
    for name, rows in [
        ("train", train),
        ("episodes", episodes),
        ("pairs", pairs),
        ("summary", list(paired_summary(pairs))),
        ("controls", controls),
        ("reference", [reference(truth, c) for c in TEST]),
        ("buffer", list(trace_buffer(folder, truth))),
        ("errors", list(audit_values(folder, pack, replan))),
        ("directions", list(audit_preferences(folder, pack, replan))),
    ]:
        verify_csv(folder, name, rows, pack)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--replan", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack, args.replan)
