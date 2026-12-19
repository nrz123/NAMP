"""R134 无人机续训与冻结评测。评测只读取快照，不把留出集的反馈写回。"""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.coverage import run_arm, save
from experiments.navigation import ARCHIVE
from namp import Config, policy
from namp.graph import DEAD, FAIL
from namp.planner import Planner
from namp.training import training_session
from scenarios.navigation import DroneGates

START = ARCHIVE.parent / "navigation133"
RESULT = ARCHIVE.parent / "navigation134"
HOLDOUT = range(134001, 134009)
# 前者决定 C 权重，后者决定树、正反馈方向历史和轮换计数。
GROUPS = {"before": (0, 0), "c_only": (1, 0), "history_only": (0, 1), "after": (1, 1)}


def read(path):
    with gzip.open(path) as stream:
        return json.load(stream)


def combine(weights, history):
    """仅在评测副本里交叉两份快照，学习次数随权重一起取。"""
    if weights["identity"] != history["identity"]:
        raise ValueError("incompatible task")
    return dict(history, weights=weights["weights"], updates=weights["updates"])


def extent(planner, graph, chain):
    # x 轴始终沿通道。用各尺度自己的格长换算最远首达格点的中心，排除图外事件。
    root_x = graph.points[graph.root][0]
    span = max(graph.points[i][0] - root_x for i in chain["arrivals"])
    return dict(
        x_m=float(span * planner.h[0] * 2 ** graph.exp[0]),
        depth=len(chain["layers"]) - 1,
        failed=chain["events"][FAIL],
        stopped=chain["events"][DEAD],
    )


def evaluate(
    case, source, config=Config(paired_feedback=False, verify_unknown=True), *, gate_anchor_peak=0.0
):
    env = DroneGates(case, gate_anchor_peak=gate_anchor_peak)
    planner = Planner(env, config)
    decisions = []
    commit_visits = policy.commit_visits

    def observe(p, passes):
        # 使用回传时已经冻结的链，包含前沿补点后的结果，不重复扩散。
        iterations.append([extent(p, graph, chain) for graph, chain in passes])
        commit_visits(p, passes)

    with (
        TemporaryDirectory() as tmp,
        training_session(planner, Path(tmp) / "frozen.gz", source=source) as (info, _),
        patch.object(policy, "commit_visits", observe),
    ):
        while env.steps < env.limit:
            if env.steps % planner.c.window == 0:
                # 与正常执行一样轮换候选。评测跳过 settle 和存档提交。
                planner.branch += 1
            iterations = []
            decision = planner.plan()
            event = planner.execute(decision)
            decisions.append(
                dict(
                    action=decision.action,
                    state=env.s.tolist(),
                    path=decision.passes[0]["path"],
                    inputs=[len(c.features.entries) for c in decision.credits],
                    reach=iterations,
                    goal_cells=len(planner.anchor_ids),
                )
            )
            if config.root_extra_iterations:
                decisions[-1].update(
                    missing=decision.passes[-1]["missing"],
                    initial_missing=decision.passes[config.value_iterations - 1]["missing"],
                    candidates=decision.candidates,
                    verification=decision.verification,
                )
            if event:
                break
        if (
            planner.C.updates
            or sum(float(n.visits.sum()) for n in planner.tree.values())
            != info["before"]["visits"]
        ):
            raise RuntimeError("evaluation modified learning statistics")
    return dict(
        case=case,
        start=info["before"]["state_sha256"],
        gate_anchor_peak=gate_anchor_peak,
        outcome=env.outcome(env.s),
        calls=env.calls - env.steps,
        steps=decisions,
    )


def evaluate_group(group, folder, origin=START):
    weights, history = GROUPS[group]
    snapshots = (origin, folder)
    target = folder / f"{group}.json.gz"
    if target.exists():
        raise FileExistsError(target)
    state = combine(
        read(snapshots[weights] / "base.json.gz"), read(snapshots[history] / "base.json.gz")
    )
    with TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "evaluation.gz"
        save(checkpoint, state)
        rows = []
        for case in HOLDOUT:
            row = evaluate(case, checkpoint)
            print(group, case, len(row["steps"]), row["outcome"], flush=True)
            rows.append(row)
        save(target, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", action="store_true", help="从 R133 复现训练和四组冻结评测")
    parser.add_argument("--source", type=Path, help="从上批目录接续")
    parser.add_argument("--first", type=int)
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    if args.replay and (args.source or args.first is not None or args.count != 32):
        parser.error("--replay uses fixed cases and checkpoints")
    if args.source and args.first is None:
        parser.error("--source requires --first")
    first = args.first if args.first is not None else 132049
    if (
        first < 1
        or args.count < 1
        or (first < HOLDOUT.stop and first + args.count > HOLDOUT.start)
    ):
        parser.error("invalid range or overlap with held-out cases")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.replay:
        run_arm("base", args.output, 132017, 32, START)
        for name in GROUPS:
            evaluate_group(name, args.output)
    else:
        run_arm("base", args.output, first, args.count, args.source or RESULT)
