"""校验 R137 归因。按日志重放两组控制，不重复训练或改写存档。"""

import argparse
import csv
import sys
from math import isclose
from pathlib import Path

import numpy as np

from benchmarks.continuation import check_frozen
from benchmarks.deeper import check_training
from benchmarks.navigation import steps
from benchmarks.root_coverage import summarize
from experiments.continuation import read
from experiments.credit import ORIGIN, PAIRED
from namp.training import _digest
from scenarios.navigation import DroneGates


def replay(case, actions, until, peak):
    env = DroneGates(case, gate_anchor_peak=peak)
    for action in actions:
        assert not env.event(env.s) and env.steps < until
        env.step(action)
    event = env.event(env.s)
    assert event or env.steps == until
    return float(event or env.score(env.s))


def check_pairs(row):
    # R137 的旧记录没有此字段，必须使用当时的过门评分回放两条分支。
    peak = row.get("gate_anchor_peak", 0.0)
    actions = [step["action"] for step in steps(row)]
    probes, calls = [], 0
    start = 0
    for window in row["windows"]:
        end = start + len(window["steps"])
        pair = window["pair"]
        if pair:
            split = pair["step"] - 1
            assert start <= split < end
            path = steps(row)[split]["passes"][0]["path"]
            level = pair["level"] - 1
            previous = path[level - 1] if level else 0
            np.testing.assert_array_equal(np.subtract(path[level], previous), pair["direction"])
            assert pair["direction"] != pair["alternative"]
            until = pair["until"]
            assert end <= until <= min(DroneGates.limit, start + PAIRED.window + 1)
            actual = replay(row["case"], actions[:end] + pair["extension"], until, peak)
            other = replay(row["case"], actions[:split] + pair["alternative_actions"], until, peak)
            assert isclose(actual, pair["actual"]) and isclose(other, pair["baseline"])
            assert isclose(pair["advantage"], (actual - other) / 2)
            probes.append(pair)
            calls += pair["calls"]
        assert window["c_updates"] == int(bool(pair and pair["advantage"]))
        start = end
    assert row["metrics"].get("pair_calls", 0) == calls
    assert row["metrics"].get("pairs", 0) == len(probes)
    return probes


def pair_rows(rows):
    """每个实际抽查窗口一行，区分动作完全相同和仅末端评分相同。"""
    for row in rows:
        actions = [step["action"] for step in steps(row)]
        end = 0
        for window in row["windows"]:
            end += len(window["steps"])
            pair = window["pair"]
            if pair is None:
                continue
            actual = actions[pair["step"] - 1 : end] + pair["extension"]
            yield dict(
                case=row["case"],
                branch=window["branch"],
                step=pair["step"],
                level=pair["level"],
                direction=pair["direction"],
                alternative=pair["alternative"],
                same_actions=actual == pair["alternative_actions"],
                branch_reward=window["branch_reward"],
                actual=pair["actual"],
                baseline=pair["baseline"],
                advantage=pair["advantage"],
                updates=window["c_updates"],
                extra_calls=pair["calls"],
            )


def audit(folder, origin=ORIGIN, first=132121, count=8):
    old, new = [read(d / "base.json.gz") for d in (origin, folder)]
    assert old["tree"] == new["tree"][: len(old["tree"])]
    train = read(folder / "base_episodes.json.gz")
    check_training(train, old, new, PAIRED, first, count)
    pairs = [p for row in train for p in check_pairs(row)]
    extra = sum(p["calls"] for p in pairs)
    out = summarize("train", train)
    out.update(
        extra_calls=extra,
        pairs=len(pairs),
        wins=sum(p["advantage"] > 0 for p in pairs),
        ties=sum(p["advantage"] == 0 for p in pairs),
        losses=sum(p["advantage"] < 0 for p in pairs),
        root_only=sum(r["metrics"]["full_root_only"] for r in train),
        directions=sum(w["credits"] for r in train for w in r["windows"]),
    )
    yield out
    for name, state in (("before", old), ("after", new)):
        rows = read(folder / f"{name}.json.gz")
        check_frozen(rows, _digest(state), PAIRED)
        inputs = [n for row in rows for step in row["steps"] for n in step["inputs"]]
        yield dict(
            summarize(name, rows),
            extra_calls=0,
            root_only=inputs.count(1),
            directions=len(inputs),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ORIGIN.parent / "navigation137")
    parser.add_argument("--source", type=Path, default=ORIGIN)
    parser.add_argument("--first", type=int, default=132121)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--pairs", action="store_true", help="改为输出逐窗口比较表")
    args = parser.parse_args()
    results = list(audit(args.folder, args.source, args.first, args.count))
    if args.pairs:
        results = list(pair_rows(read(args.folder / "base_episodes.json.gz")))
        if not results:
            parser.exit(0, "no comparisons in this batch\n")
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
