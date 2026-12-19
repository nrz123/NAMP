"""重放 R141 的预算试验、留出评测和续训复测，核对每次恢复的训练来源。"""

import argparse
import json
from math import copysign
from pathlib import Path

from benchmarks.flight_trials import (
    check_training,
    passage_stats,
    replay,
    summarize,
    verify_csv,
)
from experiments.continuation import read
from experiments.flight_turns import (
    CAPS,
    CASES,
    GROUPS,
    PILOT,
    RETEST,
    SOURCE,
    TRAIN,
    schedule,
    setup,
    trials,
)
from namp.training import _save, _summary

ARCHIVE = trials.ROOT / "navigation141"


def compare(rows, groups, cases, first, second):
    """以相同布局和初态配对。距离只比较同一对轨迹都成功穿过的门。"""
    lookup = {(r["case"], r["group"], r["name"]): r for r in rows}
    pairs = []
    for group in groups:
        for i in cases:
            a, b = [lookup[i, group, name] for name in (first, second)]
            common = min(a["passed"], b["passed"])
            pairs.append(
                dict(
                    group=group,
                    case=i,
                    first=first,
                    second=second,
                    result_a=a["outcome"],
                    result_b=b["outcome"],
                    gates_a=a["passed"],
                    gates_b=b["passed"],
                    common=common,
                    distance_sum_a=sum(a["distances"][:common]),
                    distance_sum_b=sum(b["distances"][:common]),
                )
            )
    return pairs


def matched_segments(flights):
    """只配对两组都飞到的下一门。前门的横向速度朝向下一门心时为正。"""
    lookup = {(r["case"], r["group"], r["name"]): r for r in flights}
    records = []
    for case in CASES:
        for group in GROUPS:
            a, b = [lookup[case, group, name] for name in ("error", "turn36")]
            assert all(a[k] == b[k] for k in ("initial", "gates", "gains", "wind"))
            for gate, (prev, dest) in enumerate(zip(a["gates"], a["gates"][1:]), 2):
                start, stop = int(2 * prev[0]), int(2 * dest[0])
                if stop > min(len(a["steps"]), len(b["steps"])):
                    break
                segment = dict(case=case, group=group, gate=gate, gap=dest[0] - prev[0])
                for r in (a, b):
                    s = r["steps"][start - 1]["state"]
                    segment[r["name"] + "_vy"] = copysign(1, dest[1] - s[1]) * s[4]
                    segment[r["name"] + "_pass"] = int(stop < len(r["steps"]))
                records.append(segment)
    return records


def audit(folder, pack=False):
    start = end = _summary(read(SOURCE))
    train_rows = []
    for case, group in TRAIN:
        before = end
        work = folder / str(case)
        end = check_training(work, "turn36", case, group, before, setup)
        row = read(work / "episode.json.gz")
        train_rows.append(
            dict(
                case=case,
                group=group,
                outcome=row["outcome"],
                steps=row["steps"],
                windows=end["branches"] - before["branches"],
                updates=end["c_updates"] - before["c_updates"],
                visits=end["visits"],
                cumulative=end["c_updates"],
                state=end["state_sha256"],
            )
        )
    path = folder / "flights.json.gz"
    if pack:
        flights = [
            json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))
        ]
    else:
        flights = read(path)

    # 独立检查实验名单，避免重复计数、漏记失败或错误地从中途存档启动。
    expected = {(case, group, name, start["state_sha256"]) for case, group, name in schedule()}
    expected.update((case, "gust", "turn36", end["state_sha256"]) for case in RETEST)
    assert len(expected) == len(flights)
    rows = []
    for r in flights:
        expected.remove((r["case"], r["group"], r["name"], r["source"]))
        item = replay(r, setup)
        if r["source"] == end["state_sha256"]:
            item["name"] = "after"
        rows.append(item)
    assert not expected
    main = [r for r in rows if r["case"] in CASES and r["name"] != "after"]
    budget = [r for r in rows if r["case"] in PILOT]
    after = [
        r for r in rows if r["case"] in RETEST and r["group"] == "gust" and r["name"] != "error"
    ]
    stats, pairs = [], []
    for phase, batch, groups, cases, names in (
        ("pilot", budget, ("gust",), PILOT, tuple(CAPS)),
        ("test", main, GROUPS, CASES, ("error", "turn36")),
        ("retest", after, ("gust",), RETEST, ("turn36", "after")),
    ):
        for result in summarize(batch, groups, names, cases):
            print(phase, result["group"], result["name"], result["goals"], result["passes"])
            stats.append(dict(phase=phase, **result))
        pairs.extend(dict(phase=phase, **p) for p in compare(batch, groups, cases, *names))
    gaps = [
        dict(name=name, **entry)
        for name in ("error", "turn36")
        for entry in passage_stats(
            [
                r
                for r in flights
                if r["case"] in CASES
                and r["source"] == start["state_sha256"]
                and r["name"] == name
            ]
        )
    ]
    for key, records in (
        ("summary", stats),
        ("episodes", rows),
        ("pairs", pairs),
        ("training", train_rows),
        ("passages", gaps),
        (
            "matched_segments",
            matched_segments([r for r in flights if r["source"] == start["state_sha256"]]),
        ),
    ):
        verify_csv(folder, key, records, pack)
    if pack:
        _save(path, flights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)
