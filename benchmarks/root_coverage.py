"""R136 复核根动作覆盖、实际执行和训练连续性。复核不会更新 C 或 PUCT。"""

import argparse
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from benchmarks.continuation import check_frozen
from benchmarks.deeper import check_training
from benchmarks.navigation import guide, steps
from experiments.continuation import evaluate, read
from experiments.deeper import DEEP
from experiments.root_coverage import BATCH, COVER, SOURCE, START
from namp import fine, policy
from namp.planner import Planner
from namp.training import _digest, _save, training_session
from scenarios.navigation import DroneGates


def reference():
    """R135 只留了轨迹。重算动作评分与未知质量，逐例核对原始记录。"""
    choose = Planner._choose_action
    rows = []

    def record(planner, graph, *args):
        decision = choose(planner, graph, *args)
        missing = policy.root_missing(graph)
        extra.append(
            dict(
                missing=missing,
                initial_missing=missing,
                candidates=decision.candidates,
                verification=decision.verification,
            )
        )
        return decision

    with patch.object(Planner, "_choose_action", record):
        for original in read(SOURCE / "after.json.gz"):
            extra = []
            row = evaluate(original["case"], SOURCE / "base.json.gz", DEEP)
            assert _digest(original) == _digest(row)
            for step, info in zip(row["steps"], extra, strict=True):
                step.update(info)
            rows.append(row)
    return rows


def cost_switches(rows, source):
    """固定后继价值，只加回当步的行为成本。格内采样种子由格点决定。"""
    changed = 0
    with TemporaryDirectory() as tmp:
        for row in rows:
            env = DroneGates(row["case"])
            planner = Planner(env, COVER)
            with training_session(planner, Path(tmp) / "cost.gz", source=source):
                for step in row["steps"]:
                    planner.plan_root = planner.boundary.root()
                    actions, scores = zip(*step["candidates"])
                    costs = [
                        fine._make_row(
                            planner,
                            planner.plan_root,
                            tuple(a),
                            fitted=i >= len(planner.actions),
                        ).cost
                        for i, a in enumerate(actions)
                    ]
                    q = np.asarray(scores)
                    changed += int(q.argmax() != (q + costs).argmax())
                    env.step(step["action"])
    return changed


def inspect_step(step, group):
    # 训练保存每一轮，冻结记录保存第三轮和末轮。前九行始终是同一组代表动作。
    if group == "train":
        passes = step["passes"]
        start = passes[COVER.value_iterations - 1]["missing"]
        final = passes[-1]["missing"]
        rounds = len(passes)
        for i, record in enumerate(passes):
            assert (record["target"] is None) == (i < COVER.value_iterations)
            if i >= COVER.value_iterations:
                assert any(passes[i - 1]["missing"])
    else:
        start, final = step["initial_missing"], step["missing"]
        rounds = len(step["reach"])
    actions, scores = zip(*step["candidates"])
    n = len(DroneGates.actions)
    assert list(map(tuple, actions[:n])) == DroneGates.actions
    assert len(final) == len(actions) and len(final) in (n, n + 1)
    assert all(0 <= u <= 1 + 1e-10 for u in start + final)
    if group != "original":
        assert not any(final) or rounds == COVER.value_iterations + COVER.root_extra_iterations
    assert np.isfinite(scores).all()
    chosen = actions.index(step["action"])
    original = actions.index(step["verification"]["original"])
    assert step["verification"]["unknown"] == final[original]
    return dict(
        iterations=rounds,
        missing_at_min=sum(u > 0 for u in start[:n]),
        missing_at_end=sum(u > 0 for u in final[:n]),
        any_missing=int(any(final)),
        chosen_missing=int(final[chosen] > 0),
        fitted_chosen=int(chosen >= n),
        changed_by_check=int(chosen != original),
    )


def summarize(group, rows):
    training = group == "train"
    trajectories = [steps(r) if training else r["steps"] for r in rows]
    decisions = [inspect_step(s, group) for trajectory in trajectories for s in trajectory]
    return dict(
        group=group,
        episodes=len(rows),
        gate1=sum(len(t) > 5 for t in trajectories),
        gate2=sum(len(t) > 11 for t in trajectories),
        gate3=sum(len(t) > 17 for t in trajectories),
        goal=sum(r["outcome"] == "goal" for r in rows),
        steps=len(decisions),
        **{key: sum(d[key] for d in decisions) for key in decisions[0]},
        calls_per_step=round(sum(r["calls"] for r in rows) / len(decisions), 2),
    )


def gate_diagnostic(rows):
    """离线诊断。只从已通过第一门又在第二门处失败的轨迹切换到参考控制器。"""
    failed = [row for row in rows if len(row["steps"]) == 11]
    high = sum(
        row["steps"][-1]["state"][2] >= DroneGates.gates[1][2] + DroneGates.half_height
        for row in failed
    )
    witnesses = []
    for row in failed:
        env = DroneGates(row["case"])
        for step in row["steps"][:5]:
            env.step(step["action"])
        while env.steps < 11 and not env.event(env.s):
            env.step(guide(env))
        if env.steps == 11 and not env.event(env.s):
            witnesses.append(row["case"])
    return dict(fail_at_gate2=len(failed), above_opening=high, guide_passed=witnesses)


def audit(folder):
    start, end = [read(d / "base.json.gz") for d in (SOURCE, folder)]
    train = read(folder / "base_episodes.json.gz")
    check_training(train, start, end, COVER, START, BATCH)
    previous = read(folder / "reference.json.gz")
    check_frozen(previous, _digest(start), DEEP)
    results = [summarize("train", train), summarize("original", previous)]
    print(
        "original 去掉即时行为成本后首选变化",
        cost_switches(previous, SOURCE / "base.json.gz"),
        file=sys.stderr,
    )
    for group, snapshot in (("before", start), ("after", end)):
        rows = read(folder / f"{group}.json.gz")
        check_frozen(rows, _digest(snapshot), COVER)
        results.append(summarize(group, rows))
        print(group, gate_diagnostic(rows), file=sys.stderr)
        source = SOURCE if group == "before" else folder
        print(
            group,
            "去掉即时行为成本后首选变化",
            cost_switches(rows, source / "base.json.gz"),
            file=sys.stderr,
        )
        # 同一初态可直接比较首步。轨迹分叉后，不将不同状态上的选择视作配对观测。
        pairs = [
            (old["steps"][0], new["steps"][0]) for old, new in zip(previous, rows, strict=True)
        ]
        print(
            group,
            "起步动作变化",
            sum(a["action"] != b["action"] for a, b in pairs),
            "尺度变化",
            sum(a["path"] != b["path"] for a, b in pairs),
            file=sys.stderr,
        )
        previous = rows
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=SOURCE.parent / "navigation136")
    parser.add_argument("--reference", action="store_true", help="从 R135 重建对照组明细")
    args = parser.parse_args()
    if args.reference:
        args.folder.mkdir(exist_ok=True, parents=True)
        _save(args.folder / "reference.json.gz", reference())
    else:
        audit(args.folder)
