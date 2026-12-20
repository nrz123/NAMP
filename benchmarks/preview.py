"""R150 重放训练、同初态评测与控制基线。精确标签一律在规划结束后生成。"""

import argparse
from dataclasses import asdict
from pathlib import Path

from benchmarks.diverse import baseline, check, training
from benchmarks.flight_trials import verify_csv
from benchmarks.horizon_lp import first_loss
from benchmarks.horizon_witness import solve
from benchmarks.horizons import CONTROLS, beam, outcome, reference, summarize
from experiments.diverse import CFG, read
from experiments.preview import (
    ARCHIVE,
    OLD,
    PREVIOUS,
    REPLAY,
    STREAMS,
    TASKS,
    TEST,
    donor,
    transfer,
)
from namp.training import _save


def stored(folder, task, phase, cases, pack):
    """单回合文件只在生成存档时需要。回放仅读合并包。"""
    parent = folder / task
    target = parent / f"{phase}.json.gz"
    if pack:
        _save(target, [read(parent / f"{phase}_{c}.json.gz") for c in cases])
    batch = read(target)
    assert [r["case"] for r in batch] == list(cases)
    return batch


def methods(folder, task, pack):
    """先比较新初态，再单列 R149 已知案例，避免重复计数。"""
    a, b = folder / "a", folder / "b"
    after = stored(a, task, "after", (*TEST, *REPLAY), pack)
    yield "test", "original", PREVIOUS, OLD, stored(a, task, "original", TEST, pack)
    yield "test", "before", a, TASKS, stored(a, task, "before", TEST, pack)
    yield "test", "a", a, TASKS, after[: len(TEST)]
    yield "test", "b", b, TASKS, stored(b, task, "after", TEST, pack)
    for phase in CONTROLS:
        policy = beam if phase == "beam12" else None
        batch = [baseline(task, phase, c, tasks=TASKS, policy=policy) for c in TEST]
        yield "test", phase, a, TASKS, batch
    yield "replay", "original", PREVIOUS, OLD, stored(PREVIOUS, task, "after", REPLAY, False)
    yield "replay", "a", a, TASKS, after[len(TEST) :]


def reserve_counts(env):
    """储能任务独立计数。功率相对零控制的差为 0.11n，储能量的差为 0.11Σn。"""
    states = {(0, 0)}
    counts = []
    base = env.s
    for _ in range(env.limit):
        base = env.predict(base, [0.0])
        updated = set()
        for n, total in states:
            for j in range(n - 2, n + 3):
                point = (base[0] + 0.11 * (total + j), base[1] + 0.11 * j)
                if not env.event(point):
                    updated.add((j, total + j))
        states = updated
        counts.append(len(states))
    return counts


def label_case(task, case, split):
    label = reference(task, case)
    make = OLD[task][0]
    env = make(case)
    actions = solve(env)
    if task == "reserve":
        assert bool(reserve_counts(env)[-1]) == (actions is not None)
    if actions is not None:
        assert label["feasible"] and len(actions) == env.limit
        for u in actions:
            assert u in env.actions[:, 0] and not env.event(env.step([u]))
    return dict(split=split, **label, grid_feasible=int(actions is not None))


def audit(folder, pack, replan):
    config = folder / "config.json.gz"
    if pack:
        _save(config, asdict(CFG))
    assert read(config) == read(PREVIOUS / "config.json.gz") == asdict(CFG)
    train, episodes, pairs, summary = [], [], [], []
    for task in TASKS:
        for stream, cases in STREAMS.items():
            logs = training(
                folder / stream,
                task,
                tasks=TASKS,
                cases=cases,
                start=transfer,
                previous=donor,
                outcome=outcome,
            )
            train.extend(dict(stream=stream, **r) for r in logs)
        labels = {
            c: label_case(task, c, split)
            for split, cases in [("test", TEST), ("replay", REPLAY)]
            for c in cases
        }
        for split, method, root, tasks, batch in methods(folder, task, pack):
            cases = TEST if split == "test" else REPLAY
            block = []
            for c, r in zip(cases, batch, strict=True):
                x = check(
                    root,
                    task,
                    r["phase"],
                    c,
                    r,
                    replan,
                    tasks=tasks,
                    controls=CONTROLS,
                    classify=outcome,
                )
                # 新旧状态特征和阶段奖励不同，物理量、真实转移与终止事件必须完全相同。
                env = OLD[task][0](c)
                for step in r["path"]:
                    assert env.step(step["action"]).tolist() == step["state"]
                assert env.outcome(env.s) == x["outcome"]
                possible = labels[c]["feasible"]
                assert possible or not x["success"]
                if method in CONTROLS:
                    assert labels[c]["grid_feasible"] or not x["success"]
                loss, forced = None, None
                if possible and not x["success"]:
                    loss, forced = first_loss(OLD[task][0](c), r["path"])
                labels[c][method] = x["success"]
                x["phase"] = method
                # 新场景每次初始化额外读取 16 个相位的 4 个方程值。向量运算另计。
                setup = 0 if tasks is OLD else 4 * env.period
                block.append(
                    dict(
                        split=split,
                        **x,
                        setup_calls=setup,
                        feasible=possible,
                        first_loss=loss,
                        forced_by=forced,
                    )
                )
            summary.append(dict(split=split, **summarize(block), setup_calls=setup))
            episodes.extend(block)
            print(task, split, method, summary[-1]["success"], flush=True)
        for label in labels.values():
            for method in ("before", "b", *CONTROLS):
                label.setdefault(method, None)
            pairs.append(label)
    for name, rows in [
        ("train", train),
        ("episodes", episodes),
        ("pairs", pairs),
        ("summary", summary),
    ]:
        verify_csv(folder, name, rows, pack)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--replan", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack, args.replan)
