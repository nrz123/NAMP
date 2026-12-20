"""核对 R134 的训练连续性、冻结评测轨迹和相同输入下的 C 方向变化。"""

import csv
import sys
from collections import Counter
from statistics import mean

import numpy as np
import torch

from benchmarks.navigation import check_episode, check_path
from experiments.continuation import GROUPS, HOLDOUT, RESULT, START, combine, read
from experiments.direction_probe import PATHS
from namp import FixedConfig as Config
from namp.attention import AttentionPriorC, SparseChain, output_heads
from namp.puct import PUCT
from namp.search import top_blend
from namp.training import _digest
from scenarios.navigation import DroneGates


def check_training(before, after):
    rows = read(RESULT / "base_episodes.json.gz")
    assert [r["case"] for r in rows] == list(range(132017, 132049))
    previous = _digest(before)
    for row in rows:
        check_episode(row)
        info = row["training"]
        assert info["loaded"] and info["before"]["state_sha256"] == previous
        assert info["after"]["visits"] - info["before"]["visits"] == 2 * row["steps"]
        assert info["after"]["c_updates"] - info["before"]["c_updates"] == sum(
            w["c_updates"] for w in row["windows"]
        )
        previous = info["after"]["state_sha256"]
    assert _digest(after) == previous
    return rows


def direction_changes(before, after):
    # 对同一份旧树的每个上下文只评分一次。所有候选、访问量与回报均固定。
    cfg = Config()
    dim = before["identity"]["dim"]
    nets = []
    for state in (before, after):
        net = AttentionPriorC(dim, cfg.c_window, cfg.seed)
        net.restore_weights(state["weights"])
        nets.append(net)
    changes = Counter()
    for exp, entries, directions, visits, rewards in before["tree"]:
        chain = SparseChain((cfg.c_window,) * dim, tuple((tuple(i), p) for i, p in entries))
        candidates = np.array(directions)
        heads = output_heads(candidates, np.array(exp) < cfg.max_exp)
        node = PUCT(
            torch.tensor(visits, dtype=torch.double), torch.tensor(rewards, dtype=torch.double)
        )
        priors = [net.prior(chain.matrix, heads=heads) for net in nets]
        chosen = [
            top_blend(cfg, candidates, *node.legacy_rank(prior, cfg.search_budget))[0]
            for prior in priors
        ]
        changes["contexts"] += 1
        changes["prior_top_changed"] += int(priors[0].argmax() != priors[1].argmax())
        changes["direction_changed"] += int(not np.array_equal(*chosen))
    return dict(changes)


def check_frozen(rows, expected, config=Config()):
    assert [r["case"] for r in rows] == list(HOLDOUT)
    for row in rows:
        assert row["start"] == expected
        env = DroneGates(row["case"])
        for step in row["steps"]:
            assert not env.event(env.s) and env.steps < env.limit
            np.testing.assert_allclose(
                env.step(step["action"]), step["state"], rtol=0, atol=1e-10
            )
            check_path(step["path"], config)
            assert len(step["path"]) == len(step["inputs"])
            assert (
                config.value_iterations
                <= len(step["reach"])
                <= (config.value_iterations + config.root_extra_iterations)
            )
            for iteration in step["reach"]:
                assert len(iteration) == 1 + len(step["path"])
                assert all(0 <= level["depth"] <= config.depth for level in iteration)
        assert env.event(env.s) and env.outcome(env.s) == row["outcome"]


def summary(group, rows):
    # 每个初态取执行第一步之前最后一次完整迭代，避免因失败时刻不同而改变样本数。
    first = [r["steps"][0]["reach"][-1] for r in rows]
    fine = [levels[0] for levels in first]
    coarse = [levels[-1] for levels in first]
    return dict(
        group=group,
        episodes=len(rows),
        gate1=sum(len(r["steps"]) > 5 for r in rows),
        gate2=sum(len(r["steps"]) > 11 for r in rows),
        goal=sum(r["outcome"] == "goal" for r in rows),
        fine_m=mean(c["x_m"] for c in fine),
        coarse_m=mean(c["x_m"] for c in coarse),
        increased=sum(c["x_m"] > f["x_m"] for f, c in zip(fine, coarse)),
        reduced=sum(c["x_m"] < f["x_m"] for f, c in zip(fine, coarse)),
        mean_dead=mean(c["stopped"] for c in coarse),
        first_gate_lateral_m=mean(abs(r["steps"][4]["state"][1] - 0.65) for r in rows),
        first_gate_vertical_m=mean(abs(r["steps"][4]["state"][2] - 2.45) for r in rows),
        calls_per_step=round(
            sum(r["calls"] for r in rows) / sum(len(r["steps"]) for r in rows), 2
        ),
    )


def audit():
    states = read(START / "base.json.gz"), read(RESULT / "base.json.gz")
    check_training(*states)
    print(direction_changes(*states), file=sys.stderr)
    results = []
    for group, (i, j) in GROUPS.items():
        rows = read(RESULT / f"{group}.json.gz")
        check_frozen(rows, _digest(combine(states[i], states[j])))
        results.append(summary(group, rows))
    # 将原选择与交换方案按实际分配的方向重新配对，每条留出初态均覆盖两种起步方案。
    original = read(RESULT / "before.json.gz")
    swapped = read(RESULT / "swapped.json.gz")
    check_frozen(swapped, _digest(states[0]))
    paired = {name: [] for name in PATHS}
    for a, b in zip(original, swapped, strict=True):
        for name, path in PATHS.items():
            (used,) = [row for row in (a, b) if row["steps"][0]["path"] == path]
            paired[name].append(used)
    for name, rows in paired.items():
        results.append(summary(name, rows))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    audit()
