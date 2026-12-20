"""独立回放 R156。校验同流存档、全程轨迹与方向对，再核对冻结评测和精确估值。"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix

from benchmarks.flight_trials import check_state, verify_csv
from benchmarks.learning import (
    audit_values,
    control,
    exact,
    packed,
    paired_summary,
    reference,
    replay,
    trace_buffer,
)
from benchmarks.preview import stored
from experiments.diverse import read
from experiments.rank_probes import estimate, preference
from experiments.ranking import (
    ARCHIVE,
    CFG,
    PHASES,
    PREFERENCE,
    STREAMS,
    TASKS,
    TEST,
    frozen,
    transfer,
)
from namp.attention import AttentionPriorC
from namp.training import _digest, _summary


def check_trace(env, row):
    """从给定前缀继续播放，校验真正执行的每步报酬，越界之后不再发奖。"""
    for action, reward in zip(row["actions"], row["rewards"], strict=True):
        assert not env.event(env.s) and env.steps < env.limit and max(map(abs, action)) <= 1
        s = env.step(action)
        assert reward == (env.event(s) or env.waypoint_reward(s))
    assert env.event(env.s) or env.steps == env.limit


def differences(actual, other, remaining, gamma):
    """独立用折扣向量核对反馈。早停分支缺失的尾部贡献为零。"""
    disc = gamma ** np.arange(1, remaining + 1)
    horizons = sorted({min(h, remaining) for h in (4, 8, 16, remaining)})

    def prefix(a, h):
        return disc[: min(h, len(a))] @ a[:h]

    return horizons, [float(prefix(actual, h) - prefix(other, h)) for h in horizons]


def validate_train(folder, t, g):
    root = folder / g / t
    start = read(root / "start.json.gz")
    assert start == transfer(t, g)
    previous = _summary(start)
    make = TASKS[t][0]
    for c, r in zip(STREAMS[g], read(root / "train.json.gz"), strict=True):
        info = r["training"]
        assert info["loaded"] and info["before"] == previous
        after = info["after"]
        (w,) = r["windows"]
        assert previous["branches"] + 1 == w["branch"] == after["branches"]
        env = make(c)
        steps = w["steps"]
        rewards = []
        rounds = priors = 0
        for s in steps:
            check_state(env, s)
            assert s["reward"] == (env.event(env.s) or env.waypoint_reward(env.s))
            rewards.append(s["reward"])
            paths = s["paths"]
            assert (
                CFG.value_iterations
                <= len(paths)
                <= CFG.value_iterations + CFG.root_extra_iterations
            )
            assert all(0 < len(p) < CFG.max_scales for p in paths)
            rounds += len(paths)
            priors += sum(map(len, paths))
        assert r["steps"] == len(steps) and (env.event(env.s) or env.steps == env.limit)
        assert env.event(env.s) == r["event"]
        m = r["metrics"]
        assert rounds == m["complete_iterations"] == m["direction_searches"]
        assert priors == m["prior_calls"]
        assert not any(
            m.get(k) for k in ("calibration_calls", "bound_checks", "verification_calls")
        )
        assert r["calls"] == CFG.warmup + len(env.actions) + m["oracle_samples"]
        gaps = []
        calls = later = delayed = reversed_sign = 0
        for pair in w["pairs"]:
            j = pair["step"]
            paths = steps[j]["paths"]
            choices = [
                (i, np.subtract(e, path[k - 1] if k else np.zeros(len(e))).tolist())
                for i, path in enumerate(paths)
                for k, e in enumerate(path)
            ]
            index, delta = choices[pair["level"]]
            assert delta == pair["direction"] and delta != pair["alternative"]
            later += index > 0
            alt = pair["alt"]
            other = make(c)
            for s in steps[:j]:
                check_state(other, s)
            check_trace(other, alt)
            h, d = differences(rewards[j:], alt["rewards"], env.limit - j, env.gamma)
            assert pair["horizons"] == h
            np.testing.assert_allclose(d, pair["gaps"], rtol=0, atol=1e-13)
            assert abs(np.mean(d) - pair["gap"]) < 1e-13
            if abs(pair["gap"]) > CFG.rank_min:
                gaps.append(pair["gap"])
                delayed += abs(d[0]) <= CFG.rank_min
                reversed_sign += abs(d[0]) > CFG.rank_min and d[0] * pair["gap"] < 0
            calls += alt["calls"]
        n = len(w["pairs"])
        assert n == m.get("pairs", 0) and calls == m.get("pair_calls", 0)
        assert abs(after["visits"] - previous["visits"] - 2 * n) < 1e-8
        assert abs(after["returns"] - previous["returns"]) < 1e-8
        assert (
            len(gaps)
            == n - m.get("ties", 0)
            == len(w["updates"])
            == after["c_updates"] - previous["c_updates"]
        )
        for update, gap in zip(w["updates"], gaps, strict=True):
            assert update["kind"] == "trajectory_rank" and np.isfinite(update["loss"])
            weight = abs(gap) / (abs(gap) + CFG.rank_scale)
            assert update["weight"] in (weight, 0.25 * weight)
        if not gaps:
            assert previous["c_sha256"] == after["c_sha256"]
        previous = after
        yield dict(
            task=t,
            stream=g,
            case=c,
            steps=env.steps,
            success=int(not r["event"]),
            pairs=n,
            later=later,
            updates=len(gaps),
            effective=int(bool(gaps)),
            delayed=delayed,
            reversed_sign=reversed_sign,
            calls=r["calls"],
            pair_calls=calls,
        )
    assert previous == _summary(read(root / "learner.json.gz"))


@torch.no_grad()
def directions(folder, pack, replan):
    """固定输入和两个候选，分别读取续训前后网络。两条流使用相同标签。"""
    ids = [(t, c) for c in PREFERENCE for t in TASKS]
    logs = packed(folder, "preference", [f"{t}_{c}" for t, c in ids], pack)
    nets = {}
    for (t, c), r in zip(ids, logs, strict=True):
        assert (r["task"], r["case"]) == (t, c)
        origin = "ab"[(c - PREFERENCE.start) % 2]
        assert r["origin"] == origin and r["source"] == _digest(
            read(folder / origin / t / "start.json.gz")
        )
        if replan:
            assert _digest(preference(folder, t, c)) == _digest(r)
        make = TASKS[t][0]
        for branch in ("main", "alt"):
            check_trace(make(c), r[branch])
        env = make(c)
        _, gaps = differences(r["main"]["rewards"], r["alt"]["rewards"], env.limit, env.gamma)
        gap = float(np.mean(gaps))
        for g in STREAMS:
            row = dict(
                task=t,
                case=c,
                origin=origin,
                stream=g,
                level=r["level"],
                gap4=gaps[0],
                gap8=gaps[1],
                gap16=gaps[2],
                end=gaps[3],
                gap=gap,
            )
            for phase, name in PHASES.items():
                key = (t, g, phase)
                if key not in nets:
                    net = AttentionPriorC(3, CFG.c_window, CFG.seed)
                    net.restore_weights(read(folder / g / t / f"{name}.json.gz")["weights"])
                    nets[key] = net
                logits = nets[key](csr_matrix(r["matrix"]), heads=torch.tensor(r["heads"]))
                margin = float(logits.numpy() @ np.subtract(r["target"], r["other"]))
                valid = abs(gap) > CFG.rank_min
                row[phase + "_margin"] = round(margin, 10)
                row[phase + "_correct"] = (
                    (float(margin * gap > 0) + 0.5 * (margin == 0)) if valid else None
                )
                row[phase + "_loss"] = (
                    round(float(np.logaddexp(0, -np.sign(gap) * margin)), 10) if valid else None
                )
            yield row


def rank_summary(rows):
    """相同初态下的方向和轨迹标签始终一起重采样，避免把两个学习器当成两份证据。"""
    draws = np.random.default_rng(156).integers(0, len(PREFERENCE), (10000, len(PREFERENCE)))
    for g in STREAMS:
        for target in ("gap", "end"):
            valid = [r for r in rows if r["stream"] == g and abs(r[target]) > CFG.rank_min]
            by_seed = np.zeros((len(PREFERENCE), 3))
            for r in valid:
                signs = [np.sign(r[k + "_margin"] * r[target]) for k in PHASES]
                by_seed[r["case"] - PREFERENCE.start] += [1, *(0.5 + 0.5 * np.array(signs))]
            n, before, after = by_seed.sum(axis=0)
            counts, old, new = by_seed[draws].sum(axis=1).T
            usable = counts > 0
            interval = (
                np.quantile((new[usable] - old[usable]) / counts[usable], [0.025, 0.975])
                if usable.any()
                else (None, None)
            )
            yield dict(
                stream=g,
                target=target,
                n=int(n),
                first_wins=sum(r[target] > 0 for r in valid),
                before=before,
                after=after,
                flips=sum(r["after_margin"] * r["before_margin"] < 0 for r in valid),
                lo=interval[0],
                hi=interval[1],
            )


def policy_errors(folder, pack, replan, truth):
    """区分 Q 值首选、扣风险后的首选和包含连续拟合后的实际动作。"""
    modes = ("cross", "symmetric")
    errors = list(audit_values(folder, pack, replan, modes=modes, run=estimate, truth=truth))
    logs = read(folder / "value.json.gz")
    for record, (r, mode) in zip(
        errors, ((r, mode) for r in logs for mode in modes), strict=True
    ):
        assert record["mode"] == mode
        q = truth[tuple(r["state"])]
        target = round(2 * r[mode]["action"][0])
        idx = [0, -2, 2, -1, 1].index(target)
        yield dict(
            **record,
            q_best=int(np.argmax(r[mode]["q"])),
            executed=idx,
            score_loss=q.max() - q[np.argmax(r[mode]["score"])],
            executed_loss=q.max() - q[idx],
        )


def pre_peak(folder):
    """事后诊断。第一个高负荷步执行前记录状态，提前终止的轨迹保留空值。"""
    for task, count in (("buffer", 10), ("thermal", 14), ("drift", 12)):
        for stream in STREAMS:
            for phase in PHASES:
                for r in read(folder / stream / task / f"{phase}.json.gz"):
                    path = r["path"]
                    x, y = path[count - 1]["state"][:2] if len(path) > count else (None, None)
                    yield dict(
                        task=task,
                        stream=stream,
                        phase=phase,
                        case=r["case"],
                        elapsed=count,
                        x=x,
                        y=y,
                        steps=len(path),
                    )


def audit(folder, pack=False, replan=False):
    assert read(folder / "config.json.gz") == asdict(CFG)
    train, episodes, pairs, controls = [], [], [], []
    truth = exact()
    for t in TASKS:
        for c in TEST:
            controls.extend(control(t, c, h, tasks=TASKS) for h in (1, 3))
        for g in STREAMS:
            train.extend(validate_train(folder, t, g))
            logs = {k: stored(folder / g, t, k, TEST, pack) for k in PHASES}
            for i, c in enumerate(TEST):
                before, after = [
                    replay(
                        folder,
                        t,
                        g,
                        c,
                        k,
                        logs[k][i],
                        replan,
                        truth,
                        tasks=TASKS,
                        cfg=CFG,
                        run=frozen,
                    )
                    for k in PHASES
                ]
                episodes.extend((before, after))
                paths = [logs[k][i]["path"] for k in PHASES]
                change = next(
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
                        first_changed=change,
                        before=before["success"],
                        after=after["success"],
                        success_delta=after["success"] - before["success"],
                        return_delta=after["discounted"] - before["discounted"],
                    )
                )
            print(
                t,
                g,
                [
                    sum(x[k] for x in pairs[-len(TEST) :])
                    for k in ("before", "after", "return_delta")
                ],
                flush=True,
            )

    comparisons = list(directions(folder, pack, replan))
    for name, rows in [
        ("train", train),
        ("episodes", episodes),
        ("pairs", pairs),
        ("summary", list(paired_summary(pairs, tasks=TASKS, tests=TEST))),
        ("controls", controls),
        ("reference", [reference(truth, c) for c in TEST]),
        ("buffer", list(trace_buffer(folder, truth))),
        ("pre_peak", list(pre_peak(folder))),
        ("errors", list(policy_errors(folder, pack, replan, truth))),
        ("directions", comparisons),
        ("rank_summary", list(rank_summary(comparisons))),
    ]:
        verify_csv(folder, name, rows, pack)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--replan", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack, args.replan)
