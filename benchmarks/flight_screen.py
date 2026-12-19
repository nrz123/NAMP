"""重放冻结评测并单独核对续训存档。"""

import csv
from collections import defaultdict
from statistics import mean

import numpy as np

from benchmarks.gate_anchors import replay
from experiments.continuation import read
from experiments.flight_screen import ROOT, SETTINGS, SOURCE, make
from namp.training import _summary

FOLDER = ROOT / "navigation139"


def score_branch(row, actions, until):
    env, _ = make(row["case"], row["name"])
    for action in actions:
        assert env.steps < until and not env.event(env.s)
        env.step(action)
    assert env.event(env.s) or env.steps == until
    return env.score(env.s)


def audit():
    start = _summary(read(SOURCE))
    groups = defaultdict(dict)
    with (FOLDER / "flights.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            assert row["source"] == start["state_sha256"]
            case = int(row["case"])
            phase = "screen" if case < 139100 else "check"
            group = groups[phase, row["name"]]
            assert case not in group
            # 仅用原始仿真动力学复算物理轨迹，不依赖各组的规划奖励。
            group[case] = replay(row)
    expected = {
        "screen": (SETTINGS, {134001, 134002}),
        "check": (("reference", "compact", "error"), set(range(139101, 139105))),
    }
    assert set(groups) == {
        (phase, name) for phase, (names, _) in expected.items() for name in names
    }
    for (phase, name), group in groups.items():
        assert set(group) == expected[phase][1]
        goals = sum(ok for _, _, ok in group.values())
        offsets = [x for d, _, _ in group.values() for x in d]
        margins = [x for _, m, _ in group.values() for x in m]
        distance = mean(offsets) if offsets else None
        print(phase, name, goals, len(group), distance, min(margins, default=None))

    folder = FOLDER / "compact"
    row = read(folder / "episode.json.gz")
    assert row["training"]["loaded"] and row["training"]["before"] == start
    end = _summary(read(folder / "learner.json.gz"))
    assert row["training"]["after"] == end
    assert row["case"] == 139001 and row["name"] == "compact"
    assert end["branches"] - start["branches"] == len(row["windows"])
    assert end["c_updates"] - start["c_updates"] == sum(w["c_updates"] for w in row["windows"])
    assert end["visits"] - start["visits"] == 2 * sum(w["pair"] is not None for w in row["windows"])
    env, _ = make(row["case"], row["name"])
    actions = []
    for window in row["windows"]:
        for step in window["steps"]:
            assert not env.event(env.s)
            actions.append(step["action"])
            np.testing.assert_allclose(env.step(step["action"]), step["state"], atol=1e-10, rtol=0)
            np.testing.assert_allclose(env.score(env.s), step["score"], atol=1e-10, rtol=0)
        pair = window["pair"]
        if pair:
            prefix = actions[: pair["step"] - 1]
            actual = score_branch(row, actions + pair["extension"], pair["until"])
            alt = score_branch(row, prefix + pair["alternative_actions"], pair["until"])
            np.testing.assert_allclose(
                [actual, alt, (actual - alt) / 2],
                [pair["actual"], pair["baseline"], pair["advantage"]],
                atol=1e-10,
                rtol=0,
            )
    assert env.outcome(env.s) == row["outcome"] and env.steps == row["steps"]
    print("train", row["name"], row["outcome"], end["c_updates"] - start["c_updates"])


if __name__ == "__main__":
    audit()
