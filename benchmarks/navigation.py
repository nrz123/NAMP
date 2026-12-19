"""逐步重放 R132，核对学习存档并独立验证每个初态的可行性。"""

import gzip
import json
from collections import Counter

import numpy as np

from experiments.navigation import ARCHIVE, TASKS
from namp.training import _digest
from scenarios.navigation import Inertia2D


def guide(env):
    """只用于证明有解。手工指定绕障侧和门中心，NAMP 不接收这些控制量。"""
    if isinstance(env, Inertia2D):
        x, y, vx, vy = env.s
        waypoints = [(2.45, 1.16), (5.3, -1.15)]
        ty = next((gy for gx, gy in waypoints if x < gx - 0.23), 0)
        speed = min(1.7, 1.15 * (env.goal[0] - x))
        control = [1.2 * (speed - vx), 2.55 * (ty - y) - 1.75 * vy]
    else:
        x, y, z, _, vy, vz, _ = env.s
        _, ty, tz = next((g for g in env.gates if g[0] > x + 0.5), (10, 0.5, 2.4))
        control = [1.5 * (ty - y) - 0.89 * vy, 0.97 * (tz - z) - 0.86 * vz]
    return np.clip(control, -1, 1)


def witness(task, case):
    env = TASKS[task](case)
    path = [env.s.copy()]
    while env.steps < env.limit and not env.event(env.s):
        path.append(env.step(guide(env)))
    if env.event(env.s) != 1:
        raise AssertionError(f"no witness for {task} {case}")
    return np.array(path)


def load(name):
    with gzip.open(ARCHIVE / f"{name}.json.gz") as f:
        return json.load(f)


def steps(row):
    return [s for w in row["windows"] for s in w["steps"]]


def check_path(path, config):
    # 各维都已达到指数上限时，即使还有尺度预算，也不会强制粗化。
    assert len(path) < config.max_scales
    if len(path) < config.max_scales - 1:
        assert path and all(x == config.max_exp for x in path[-1])


def check_episode(row, config=None):
    env = TASKS[row["task"]](row["case"])
    np.testing.assert_array_equal(env.s, row["start"])
    for step in steps(row):
        assert not env.event(env.s) and env.steps < env.limit
        assert np.max(np.abs(step["action"])) <= 1
        np.testing.assert_allclose(env.step(step["action"]), step["state"], atol=1e-10, rtol=0)
        assert env.event(env.s) == step["event"]
        passes = step["passes"]
        minimum = config.value_iterations if config else 3
        extra = config.root_extra_iterations if config else 0
        assert minimum <= len(passes) <= minimum + extra
        assert [p["search"] for p in passes] == [True] + [False] * (len(passes) - 1)
        assert all(p["path"] == passes[0]["path"] for p in passes)
        if config is None:
            assert len(passes[0]["path"]) == (0 if row["arm"] == "fine" else 2)
        else:
            check_path(passes[0]["path"], config)
    assert env.steps == row["steps"]
    assert env.event(env.s) == row["event"]
    if row["outcome"] == "timeout":
        assert env.steps == env.limit and not env.event(env.s)
    else:
        assert env.outcome(env.s) == row["outcome"]


def root_only(state):
    # 每次方向选择的访问分配之和为 1。按访问量计数可包含反复使用的相同输入。
    counts = Counter()
    for exp, entries, _, visits, _ in state["tree"]:
        if len(entries) == 1:
            counts["coarse" if any(exp) else "fine"] += sum(visits)
    return counts


def audit():
    rows = load("episodes")
    assert len(rows) == 34
    for row in rows:
        check_episode(row)
    for task in TASKS:
        logs = {(r["case"], r["arm"]): r for r in rows if r["task"] == task}
        previous = logs[132000, "warmup"]["training"]["after"]
        assert previous["state_sha256"] == _digest(load(f"{task}_start"))
        for case in range(132001, 132009):
            witness(task, case)
            fine = logs[case, "fine"]["training"]
            full = logs[case, "full"]["training"]
            assert fine["loaded"] and full["loaded"]
            assert fine["before"] == full["before"] == previous
            assert full["after"]["visits"] > previous["visits"]
            assert fine["after"]["tree_sha256"] == previous["tree_sha256"]
            previous = full["after"]
        end = load(task)
        assert previous["state_sha256"] == _digest(end)
        counts = root_only(end) - root_only(load(f"{task}_start"))
        print(task, "仅含根点的首次和二次粗化输入", counts["fine"], counts["coarse"])
        for arm in ("full", "fine"):
            group = [r for r in logs.values() if r["arm"] == arm]
            count = sum(r["steps"] for r in group)
            calls = sum(r["calls"] for r in group)
            print(
                task,
                arm,
                Counter(r["outcome"] for r in group),
                count,
                calls,
                round(calls / count, 2),
            )
    print("34 条轨迹、16 个可行性见证、两条训练流已核对")


if __name__ == "__main__":
    audit()
