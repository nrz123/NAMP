"""在实验端记录每次选方向前的完整首达分布，保持规划器、评分及存档接口不变。"""

import gzip
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from benchmarks.navigation import load
from experiments.navigation import ARCHIVE, TASKS
from namp import Config, run_episode, search
from namp.graph import FAIL, GOAL
from namp.planner import Planner


def measure(graph, chain, credit, radius):
    # 统计非根首达量。不同层相加可能超过 1，不把该和当作成功概率。
    root = np.array(graph.points[graph.root])
    offsets, weights = [], []
    for i, mass in chain["arrivals"].items():
        if i != graph.root and mass > 0:
            offsets.append(np.abs(np.array(graph.points[i]) - root))
            weights.append(mass)
    delta = np.asarray(offsets, dtype=int).reshape(-1, len(root))
    weights = np.asarray(weights, dtype=float)
    outside = delta > radius
    kept = ~outside.any(axis=1)
    visible = len(credit.features.entries) - 1
    if visible != int(kept.sum()):
        raise AssertionError("inconsistent C window")
    return dict(
        level=int(any(graph.exp)),
        depth=len(chain["layers"]) - 1,
        points=len(weights),
        visible=visible,
        mass=float(weights.sum()),
        kept=float(weights[kept].sum()),
        fail=chain["events"][FAIL],
        goal=chain["events"][GOAL],
        lost_axes=outside.sum(axis=0).tolist(),
        nearest=int(delta.max(axis=1).min()) if len(weights) else None,
    )


@contextmanager
def observe():
    # 只在当前单进程实验中挂接，退出后恢复原函数。
    choose, plan = search.choose_direction, Planner.plan
    calls, decisions = [], []

    def track(planner, graph, chain):
        credit = choose(planner, graph, chain)
        if credit is not None:
            calls.append(measure(graph, chain, credit, planner.c.c_window // 2))
        return credit

    def decide(planner):
        start = len(calls)
        decision = plan(planner)
        decisions.append(
            dict(
                calls=calls[start:],
                anchors_seen=len(planner.anchor_ids),
                anchors_used=len(planner.branch_anchors),
            )
        )
        return decision

    with patch.object(search, "choose_direction", track), patch.object(Planner, "plan", decide):
        yield decisions


def save(path, data):
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    path.write_bytes(gzip.compress(raw, mtime=0))


def replay(task, folder):
    history = [r for r in load("episodes") if r["task"] == task and r["arm"] == "full"]
    records = []
    with TemporaryDirectory() as tmp:
        for ref in sorted(history, key=lambda r: r["case"]):
            with observe() as decisions:
                row = run_episode(
                    TASKS[task](ref["case"]),
                    Path(tmp) / "work.gz",
                    Config(paired_feedback=False, verify_unknown=True),
                    source=ARCHIVE / f"{task}_start.json.gz",
                )
            for key in ("windows", "calls", "precision", "event", "steps"):
                if json.loads(json.dumps(row[key])) != ref[key]:
                    raise RuntimeError((task, ref["case"], key))
            for key in ("before", "after"):
                if row["training"][key] != ref["training"][key]:
                    raise RuntimeError((task, ref["case"], key))
            records.append(dict(task=task, case=ref["case"], decisions=decisions))
            print(
                "R132",
                task,
                ref["case"],
                len(decisions),
                decisions[-1]["anchors_seen"],
                flush=True,
            )
    save(folder / f"{task}_trace.json.gz", records)


# 仅在实验副本中扩大窗口。原存档的非零项索引相对窗口左下角编码，须平移到新中心。
def move_window(state, width):
    old = state["identity"]["window"]
    if width < old or width % 2 != 1:
        raise ValueError("expected a wider odd window")
    shift = (width - old) // 2
    for _, entries, _, _, _ in state["tree"]:
        for item in entries:
            item[0] = [x + shift for x in item[0]]
    state["identity"]["window"] = width


@contextmanager
def motion_floor(enabled):
    """只改初始格长。取原预热样本，不增加动力学调用。"""
    if not enabled:
        yield
        return
    from namp import dynamics

    fit = dynamics.adaptive_precision
    cap = dynamics.action_widths
    lower = None

    def record(states, actions, following):
        nonlocal lower
        # 用固定半径 4，避免宽窗口组同时改变此因子的强度。
        lower = np.quantile(np.abs(np.subtract(following, states)), 0.9, axis=0) / 4
        return fit(states, actions, following)

    def apply(widths, outcomes):
        return np.maximum(cap(widths, outcomes), lower)

    with (
        patch.object(dynamics, "adaptive_precision", record),
        patch.object(dynamics, "action_widths", apply),
    ):
        yield


ARMS = {"base": (9, False), "wide": (257, False), "floor": (9, True), "both": (257, True)}


def run_arm(arm, folder, first=132009, count=8, source=None):
    width, use_floor = ARMS[arm]
    checkpoint = folder / f"{arm}.json.gz"
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    if source is None:
        state = load("drone")
        move_window(state, width)
        save(checkpoint, state)
    else:
        checkpoint.write_bytes((source / checkpoint.name).read_bytes())
    config = Config(paired_feedback=False, c_window=width, verify_unknown=True)
    records = []
    with motion_floor(use_floor):
        for case in range(first, first + count):
            env = TASKS["drone"](case)
            start = env.s.tolist()
            with observe() as decisions:
                row = run_episode(env, checkpoint, config)
            row.update(
                task="drone",
                arm=arm,
                case=case,
                start=start,
                decisions=decisions,
                outcome=env.outcome(env.s),
            )
            if records and row["training"]["before"] != records[-1]["training"]["after"]:
                raise RuntimeError("interrupted training stream")
            records.append(row)
            print(arm, case, row["steps"], row["outcome"], row["calls"], flush=True)
    save(folder / f"{arm}_episodes.json.gz", records)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", action="store_true", help="从 R132 的只读存档复现本批")
    parser.add_argument("--source", type=Path, help="从指定目录继续四条独立训练流")
    parser.add_argument("--first", type=int, help="新案例起点，默认 132017")
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()
    if args.replay and (args.source or args.first is not None or args.count != 8):
        parser.error("--replay uses the original sources and cases")
    if args.count < 1 or (args.first is not None and args.first < 1):
        parser.error("count and first must be positive")
    if args.source and args.first is None:
        parser.error("--source requires --first")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.replay:
        for task in TASKS:
            replay(task, args.output)
        for arm in ARMS:
            run_arm(arm, args.output)
    else:
        source = args.source or ARCHIVE.parent / "navigation133"
        for arm in ARMS:
            run_arm(arm, args.output, args.first or 132017, args.count, source)
