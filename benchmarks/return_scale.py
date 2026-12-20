"""对相同的真实物理轨迹重算奖励。这里不把轨迹回报当作格点 Q。"""

import argparse
import csv
from pathlib import Path

from benchmarks.diverse import search
from benchmarks.flight_trials import verify_csv
from benchmarks.horizon_lp import certificate
from experiments.bounded import ARCHIVE, OLD, PREVIOUS, REPLAY, TASKS
from experiments.diverse import read


def discounted(env, states):
    """从当前决策起折扣。失败只取终止值，无额外里程碑奖励。"""
    return sum(
        env.gamma**i * (env.event(s) or env.waypoint_reward(s)) for i, s in enumerate(states, 1)
    )


def contrast(row):
    t, c, k = row["task"], int(row["case"]), int(row["step"])
    old = OLD[t][0](c)
    path = read(PREVIOUS / "a" / t / "after.json.gz")[c - REPLAY.start]["path"]
    failed = [s["state"] for s in path[k - 1 :]]
    assert old.event(failed[-1]) == -1
    for s in path[: k - 1]:
        assert old.step(s["action"]).tolist() == s["state"]
    # 保留已执行前缀。优先使用 R150 已经验证过的贪心续行，余下两例用离线可行解。
    mode = "greedy" if int(row["greedy_finish"]) else "lp"
    if mode == "lp":
        _, actions = certificate(old, old.s, old.limit - old.steps)
    safe = []
    while old.steps < old.limit:
        u = search(old, old.s, 1)[1] if mode == "greedy" else [actions[len(safe)]]
        state = old.step(u)
        assert not old.event(state)
        safe.append(state)
    result = dict(task=t, case=c, step=k, continuation=mode)
    for group in ("original", "scale", "short"):
        env = TASKS[group][t][0](c)
        fail_value = discounted(env, failed)
        safe_value = discounted(env, safe)
        if group != "original":
            assert fail_value < 0 < safe_value
        result[group + "_fail"] = round(fail_value, 10)
        result[group + "_safe"] = round(safe_value, 10)
    return result


def audit(folder, pack):
    with (PREVIOUS / "recovery.csv").open() as f:
        rows = [contrast(row) for row in csv.DictReader(f)]
    verify_csv(folder, "returns", rows, pack)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)
