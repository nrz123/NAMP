"""重放 R140 的每条轨迹和训练比较，核对环境、存档与汇总统计。"""

import argparse
import csv
import json
from collections import Counter
from math import copysign, hypot
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.continuation import read
from experiments.flight_trials import CASES, GROUPS, NAMES, NEXT, ROOT, SOURCE, TRAIN, setup
from namp.training import _save, _summary

ARCHIVE = ROOT / "navigation140"


def check_state(env, step):
    assert not env.event(env.s) and env.steps < env.limit
    assert np.max(np.abs(step["action"])) <= 1
    state = env.step(step["action"])
    np.testing.assert_allclose(state, step["state"], atol=1e-10, rtol=0)
    return state


def check_spec(env, row):
    for key, value in env.description().items():
        if isinstance(value, str):
            assert row[key] == value
        else:
            np.testing.assert_allclose(value, row[key], atol=1e-12, rtol=0)


def replay(row, factory=setup):
    """逐步测量每次安全通过的距离，撞框的那一步不计入通过次数。"""
    env, cfg = factory(row["case"], row["group"], row["name"])
    check_spec(env, row)
    distances, margins = [], []
    for step in row["steps"]:
        assert (
            cfg.value_iterations
            <= step["iterations"]
            <= (cfg.value_iterations + cfg.root_extra_iterations)
        )
        assert 1 <= len(step["scales"]) < cfg.max_scales
        x, y, z = check_state(env, step)[:3]
        if len(distances) < len(env.gates):
            gx, gy, gz = env.gates[len(distances)]
            if x == gx and not env.event(env.s):
                distances.append(hypot(y - gy, z - gz))
                margin = min(env.half_width - abs(y - gy), env.half_height - abs(z - gz))
                assert margin > 0
                margins.append(float(margin))
    assert env.event(env.s) and row["outcome"] == env.outcome(env.s)
    if row["outcome"] == "goal":
        assert env.steps == env.limit and len(distances) == len(env.gates)
    return dict(
        group=row["group"],
        name=row["name"],
        case=row["case"],
        outcome=row["outcome"],
        steps=env.steps,
        gates=len(env.gates),
        passed=len(margins),
        calls=row["calls"],
        distances=distances,
        margins=margins,
    )


def branch_score(row, actions, until, factory):
    env, _ = factory(row["case"], row["group"], row["name"])
    for a in actions:
        assert not env.event(env.s) and env.steps < until
        env.step(a)
    assert env.steps == until or env.event(env.s)
    return env.score(env.s)


def check_training(folder, name, case, group, start, factory=setup):
    row = read(folder / "episode.json.gz")
    end = _summary(read(folder / "learner.json.gz"))
    assert (row["case"], row["group"], row["name"]) == (case, group, name)
    assert row["training"]["loaded"] and row["training"]["before"] == start
    assert row["training"]["after"] == end
    env, cfg = factory(case, group, name)
    check_spec(env, row)
    actions, pairs, updates = [], 0, 0
    for i, window in enumerate(row["windows"], 1):
        assert window["branch"] == start["branches"] + i
        for step in window["steps"]:
            check_state(env, step)
            np.testing.assert_allclose(env.score(env.s), step["score"], atol=1e-10, rtol=0)
            actions.append(step["action"])
            path = step["passes"][0]["path"]
            assert 0 < len(path) < cfg.max_scales
            assert all(p["path"] == path for p in step["passes"])
        pair = window["pair"]
        if pair:
            prefix = actions[: pair["step"] - 1]
            actual = branch_score(row, actions + pair["extension"], pair["until"], factory)
            alt = branch_score(
                row, prefix + pair["alternative_actions"], pair["until"], factory
            )
            np.testing.assert_allclose(
                [actual, alt, (actual - alt) / 2],
                [pair["actual"], pair["baseline"], pair["advantage"]],
                atol=1e-10,
                rtol=0,
            )
            pairs += 1
            updates += int(pair["advantage"] != 0)
    assert env.outcome(env.s) == row["outcome"] and env.steps == row["steps"]
    assert end["branches"] - start["branches"] == len(row["windows"])
    assert end["visits"] - start["visits"] == 2 * pairs
    assert end["c_updates"] - start["c_updates"] == updates
    print("train", name, case, row["outcome"], "pairs", pairs, "C updates", updates)
    return end


def summarize(rows, groups=GROUPS, names=NAMES, cases=CASES):
    results = []
    for group in groups:
        for name in names:
            batch = [r for r in rows if r["group"] == group and r["name"] == name]
            assert sorted(r["case"] for r in batch) == list(cases)
            counts = Counter(r["outcome"] for r in batch)
            distances = [x for r in batch for x in r["distances"]]
            margins = [x for r in batch for x in r["margins"]]
            gates = [
                sum(r["passed"] >= i for r in batch) for i in range(1, batch[0]["gates"] + 1)
            ]
            results.append(
                dict(
                    group=group,
                    name=name,
                    cases=len(batch),
                    goals=counts["goal"],
                    collision=counts["gate"],
                    boundary=counts["boundary"],
                    passes=gates,
                    mean_distance=mean(distances) if distances else None,
                    mean_margin=mean(margins) if margins else None,
                    min_margin=min(margins, default=None),
                    total_steps=sum(r["steps"] for r in batch),
                    calls=sum(r["calls"] for r in batch),
                )
            )
    return results


def passage_stats(flights):
    """相邻两门按间距计数。只统计已飞到后一门平面的轨迹，越界与撞门分列。"""
    sections = {}
    for row in flights:
        if row["group"] not in ("tight", "gust"):
            continue
        gates = row["gates"]
        for prev, (x, y, z) in zip(gates, gates[1:]):
            step = int(x * 2)
            if step > len(row["steps"]):
                break
            key = row["group"], x - prev[0]
            count = sections.setdefault(key, Counter())
            count["reached"] += 1
            # 过前一道门时的横向速度，正方向指向下一门心。分开统计通过与失败。
            before = row["steps"][int(prev[0] * 2) - 1]["state"]
            speed = copysign(1, y - before[1]) * before[4]
            if speed < 0:
                field = "away_passed" if step < len(row["steps"]) else "away_failed"
                count[field] += 1
            if step < len(row["steps"]):
                count["passed"] += 1
            elif row["outcome"] == "boundary":
                count["boundary"] += 1
            else:
                assert row["outcome"] == "gate"
                _, sy, sz = row["steps"][-1]["state"][:3]
                lateral = abs(sy - y) >= row["half_width"]
                vertical = abs(sz - z) >= row["half_height"]
                assert lateral or vertical
                axis = "both" if lateral and vertical else "lateral" if lateral else "vertical"
                count[axis] += 1
    fields = (
        "reached",
        "passed",
        "lateral",
        "vertical",
        "both",
        "boundary",
        "away_passed",
        "away_failed",
    )
    return [
        dict(group=g, gap=gap, **{k: c[k] for k in fields})
        for (g, gap), c in sorted(sections.items())
    ]


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_csv(folder, key, records, pack):
    target = folder / f"{key}.csv"
    if pack:
        table(target, records)
    else:
        with target.open(encoding="utf-8", newline="") as f:
            saved = list(csv.DictReader(f))
        assert saved == [
            {k: "" if v is None else str(v) for k, v in r.items()} for r in records
        ]


def audit(folder, pack):
    start = _summary(read(SOURCE))
    path = folder / "flights.json.gz"
    if pack:
        flights = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    else:
        flights = read(path)
    assert len(flights) == len(GROUPS) * len(NAMES) * len(CASES)
    assert all(r["source"] == start["state_sha256"] for r in flights)
    rows = [replay(r) for r in flights]
    stats = summarize(rows)
    for result in stats:
        print(result)
    for name in NAMES:
        work = folder / name
        mid = check_training(work, name, TRAIN, "gust", start)
        check_training(work / "next", name, NEXT, "random", mid)
    for key, records in (
        ("summary", stats),
        ("episodes", rows),
        ("passages", passage_stats(flights)),
    ):
        verify_csv(folder, key, records, pack)
    if pack:
        _save(path, flights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--pack", action="store_true", help="核验新目录中的评测 JSON 并生成汇总"
    )
    args = parser.parse_args()
    audit(args.folder, args.pack)
