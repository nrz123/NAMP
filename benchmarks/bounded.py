"""R151 核对同源存档、真实轨迹、失败可避免性和配对差异。"""

import argparse
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks.diverse import baseline, check, training
from benchmarks.flight_trials import verify_csv
from benchmarks.horizon_lp import first_loss
from benchmarks.horizons import CONTROLS, beam, outcome, summarize
from benchmarks.preview import label_case, stored
from benchmarks.return_scale import audit as audit_returns
from benchmarks.return_scale import discounted
from experiments.bounded import (
    ARCHIVE,
    OLD,
    PREVIOUS,
    REPLAY,
    SIGNED,
    STREAMS,
    TASKS,
    TEST,
    donor,
    schedule,
    signed_start,
    transfer,
)
from experiments.diverse import CFG, _save, read

METHODS = {
    "replay": ("original", "scale", "short", "before"),
    "test": ("original", "before", "a", "b", "signed", *CONTROLS),
}


def batches(folder, task, pack):
    """相同权重下逐项改变奖励、窗口和执行复核。旧例原始成绩取自 R150。"""
    yield (
        "replay",
        "original",
        PREVIOUS / "a",
        OLD,
        # R150 主分支的冻结包前 16 条为该轮新初态，后面是 R149 旧例。
        read(PREVIOUS / "a" / task / "after.json.gz")[: len(REPLAY)],
    )
    for group, tasks in TASKS.items():
        for phase in ("before", "after"):
            cases = schedule(group, phase)
            if not cases:
                continue
            batch = stored(folder / group, task, phase, cases, pack)
            method = "before" if group == "a" and phase == "before" else group
            if cases[0] in TEST:
                yield "test", method, folder / group, tasks, batch[: len(TEST)]
            if cases[-1] in REPLAY:
                yield "replay", method, folder / group, tasks, batch[-len(REPLAY) :]
    root = folder / "signed"
    assert read(root / task / "start.json.gz") == signed_start(folder, task)
    yield "test", "signed", root, SIGNED, stored(root, task, "before", TEST, pack)
    for phase in CONTROLS:
        policy = beam if phase == "beam12" else None
        tasks = TASKS["a"]
        logs = [baseline(task, phase, c, tasks=tasks, policy=policy) for c in TEST]
        yield "test", phase, folder / "a", tasks, logs


def episode(root, tasks, label, method, log, replan):
    task, c = label["task"], label["case"]
    x = check(
        root,
        task,
        log["phase"],
        c,
        log,
        replan,
        tasks=tasks,
        controls=CONTROLS,
        classify=outcome,
    )
    env = OLD[task][0](c)
    path = log["path"]
    # 每条轨迹的实际后继均用 R150 原模型独立重放。检查越界前是否有安全代表动作。
    for step in path:
        before = env.s
        assert env.step(step["action"]).tolist() == step["state"]
    assert outcome(task, env) == x["outcome"]
    avoidable = not x["success"] and any(
        not env.event(env.predict(before, u)) for u in env.actions
    )
    if method in ("before", "a", "b", "signed"):
        assert not avoidable
    possible = label["feasible"]
    assert not x["success"] or possible
    if method in CONTROLS:
        assert label["grid_feasible"] or not x["success"]
    loss, forced = None, None
    if possible and not x["success"]:
        loss, forced = first_loss(OLD[task][0](c), path)
    scene = tasks[task][0](c)
    ret = discounted(scene, [s["state"] for s in path])
    if method == "signed":
        # 理论界见 README。−0.30 严格分隔该组 24 步安全与提前失败的环境回报。
        assert ret > -0.30 if x["success"] else ret < -0.30
    elif method != "original":
        assert ret > 0 if x["success"] else ret < 0
    m = log.get("metrics", {})
    x["phase"] = method
    return dict(
        split=label["split"],
        **x,
        setup_calls=4 * env.period,
        feasible=possible,
        first_loss=loss,
        forced_by=forced,
        avoidable=int(avoidable),
        checks=m.get("immediate_checks", 0),
        changes=m.get("immediate_changes", 0),
        failed_all=m.get("all_failed_now", 0),
        trajectory_return=round(ret, 10),
    )


def contrasts(pairs):
    """按初态种子整组抽样，同一随机幅度下的四个任务共同进入或退出。"""
    tests = [
        (
            "test",
            TEST,
            [
                ("before", "original"),
                ("a", "original"),
                ("a", "before"),
                ("a", "b"),
                ("signed", "a"),
                ("a", "greedy"),
                ("a", "look3"),
                ("a", "beam12"),
            ],
        ),
        ("replay", REPLAY, [("scale", "original"), ("short", "scale"), ("before", "short")]),
    ]
    for split, cases, comparisons in tests:
        group = {(r["case"], r["task"]): r for r in pairs if r["split"] == split}
        for c in cases:
            assert len({group[c, t]["amplitude"] for t in OLD}) == 1
        draws = np.random.default_rng(151).integers(len(cases), size=(20000, len(cases)))
        for left, right in comparisons:
            delta = np.array(
                [[group[c, t][left] - group[c, t][right] for t in OLD] for c in cases]
            )
            means = delta.mean(axis=1)[draws].mean(axis=1)
            lo, hi = np.quantile(means, [0.025, 0.975])
            yield dict(
                split=split,
                left=left,
                right=right,
                wins=int((delta > 0).sum()),
                losses=int((delta < 0).sum()),
                ties=int((delta == 0).sum()),
                delta_pp=100 * delta.mean(),
                low_pp=100 * lo,
                high_pp=100 * hi,
            )


def audit(folder, pack, replan):
    config = folder / "config.json.gz"
    if pack:
        _save(config, asdict(CFG))
    assert read(config) == read(PREVIOUS / "config.json.gz") == asdict(CFG)
    train, episodes, pairs, summary = [], [], [], []
    for task in OLD:
        for group in TASKS:
            assert read(folder / group / task / "start.json.gz") == transfer(task, group)
        for group, cases in STREAMS.items():
            logs = training(
                folder / group,
                task,
                tasks=TASKS[group],
                cases=cases,
                start=partial(transfer, group=group),
                previous=partial(donor, group=group),
                outcome=outcome,
            )
            train.extend(dict(stream=group, **r) for r in logs)
        labels = {
            c: label_case(task, c, split)
            for split, cases in [("test", TEST), ("replay", REPLAY)]
            for c in cases
        }
        for split, method, root, tasks, batch in batches(folder, task, pack):
            cases = TEST if split == "test" else REPLAY
            block = []
            for c, log in zip(cases, batch, strict=True):
                x = episode(root, tasks, labels[c], method, log, replan)
                assert method not in labels[c]
                labels[c][method] = x["success"]
                block.append(x)
            totals = {
                k: sum(r[k] for r in block)
                for k in ("avoidable", "checks", "changes", "failed_all")
            }
            summary.append(dict(split=split, **summarize(block), **totals))
            episodes.extend(block)
            print(task, split, method, summary[-1]["success"], totals["avoidable"], flush=True)
        for r in labels.values():
            assert all(m in r for m in METHODS[r["split"]])
            for m in (*METHODS["test"], *METHODS["replay"]):
                r.setdefault(m, None)
            pairs.append(r)
    for name, rows in [
        ("train", train),
        ("episodes", episodes),
        ("pairs", pairs),
        ("summary", summary),
        ("contrasts", list(contrasts(pairs))),
    ]:
        verify_csv(folder, name, rows, pack)
    audit_returns(folder, pack)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--replan", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack, args.replan)
