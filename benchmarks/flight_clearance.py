"""重放 R142 的每个物理子步，记录球体整机通过和最小截面余量。"""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

from benchmarks.flight_trials import check_spec, check_state, check_training, verify_csv
from experiments.continuation import read
from experiments.flight_clearance import (
    CASES,
    CONTROL,
    HALF,
    LAG_CASES,
    RADIUS,
    RETEST,
    SOURCE,
    TRAIN,
    group_of,
    setup,
    trials,
)
from namp.training import _save, _summary

ARCHIVE = trials.ROOT / "navigation142"


def replay(row, arm):
    env, cfg = setup(row["case"], row["group"], row["name"])
    check_spec(env, row)
    states = []
    if arm == "online":
        steps = (s for w in row["windows"] for s in w["steps"])
    else:
        steps = row["steps"]
    for step in steps:
        if arm == "online":
            iterations = len(step["passes"])
            scales = step["passes"][0]["path"]
        else:
            iterations, scales = step["iterations"], step["scales"]
        assert (
            cfg.value_iterations
            <= iterations
            <= cfg.value_iterations + cfg.root_extra_iterations
        )
        assert 0 < len(scales) < cfg.max_scales
        states.append(check_state(env, step))
    return measure(env, row, states, arm)


def measure(env, row, states, arm):
    """供不同规划器共享相同的过门、净空和终止判据。"""
    assert env.event(env.s) and row["outcome"] == env.outcome(env.s)
    passed = []
    for i, (x, y, z) in enumerate(env.gates):
        # 只有球尾越过平面并且本门的整个扫掠区间未碰框，才累计一次成功。
        if env.s[0] < x + RADIUS or env.margins.get(i, 0) <= 1e-12:
            break
        s = states[int(x * 2) - 1]
        plane = HALF - max(abs(s[1] - y), abs(s[2] - z)) - RADIUS
        assert env.margins[i] <= plane + 1e-9
        passed.append(env.margins[i])
    if row["outcome"] == "goal":
        assert env.steps == env.limit and len(passed) == len(env.gates)
    # 分开记录球心出框、半径不足以及斜穿时的额外接触。
    reason = row["outcome"]
    fail_margin = None
    plane_axis = None
    if reason == "gate":
        i = len(passed)
        x, y, z = env.gates[i]
        fail_margin = env.margins[i]
        assert fail_margin <= 1e-12
        s = states[int(x * 2) - 1]
        dy, dz = abs(s[1] - y), abs(s[2] - z)
        plane_axis = "y" if dy > dz else "z"
        offset = max(dy, dz)
        if offset >= HALF:
            reason = "center"
        elif offset >= HALF - RADIUS - 1e-12:
            reason = "radius"
        else:
            reason = "sweep"
    return dict(
        case=env.seed,
        arm=arm,
        gates=len(env.gates),
        outcome=row["outcome"],
        reason=reason,
        plane_axis=plane_axis,
        passed=len(passed),
        steps=len(states),
        limit=env.limit,
        calls=row.get("calls") if arm == "online" else row["calls"],
        margins=passed,
        min_margin=min(passed, default=None),
        fail_margin=fail_margin,
    )


def describe(rows):
    results = []
    for arm in ("clear36", "turn36", "buffer36", "lag36", "after"):
        for gates in (6, 8, 10, 0):
            batch = [r for r in rows if r["arm"] == arm and (not gates or r["gates"] == gates)]
            counts = Counter(r["reason"] for r in batch)
            margins = [m for r in batch for m in r["margins"]]
            safe = [r["min_margin"] for r in batch if r["outcome"] == "goal"]
            results.append(
                dict(
                    arm=arm,
                    gates=gates or "all",
                    cases=len(batch),
                    goals=len(safe),
                    center=counts["center"],
                    radius=counts["radius"],
                    sweep=counts["sweep"],
                    boundary=counts["boundary"],
                    passed=len(margins),
                    scheduled=sum(r["gates"] for r in batch),
                    median_passed=median(r["passed"] for r in batch),
                    mean_margin=mean(margins) if margins else None,
                    min_margin=min(margins, default=None),
                    extra_5cm=sum(m >= 0.05 for m in safe),
                    extra_10cm=sum(m >= 0.10 for m in safe),
                    steps=sum(r["steps"] for r in batch),
                    calls=sum(r["calls"] for r in batch),
                )
            )
    return results


def segments(rows, flights):
    """以进入某段的次数作分母，避免把终止后未尝试的门也记为碰撞。"""
    counts = {key: Counter() for key in ("first", "1.5", "2.0", "2.5")}
    for row in rows:
        if row["arm"] != "clear36":
            continue
        gates = flights[row["case"], row["arm"]]["gates"]
        for i, (x, _, _) in enumerate(gates):
            key = str(x - gates[i - 1][0]) if i else "first"
            if i == row["passed"]:
                counts[key][row["reason"]] += 1
                break
            counts[key]["passed"] += 1
    return [
        dict(
            spacing=key,
            attempts=c.total(),
            passed=c["passed"],
            center=c["center"],
            radius=c["radius"],
            sweep=c["sweep"],
            boundary=c["boundary"],
        )
        for key, c in counts.items()
    ]


def paired(rows, flights):
    lookup = {(r["case"], r["arm"]): r for r in rows}
    pairs = []
    for label, cases, first, second in (
        ("anchors", CONTROL, "turn36", "clear36"),
        ("buffer", CONTROL, "turn36", "buffer36"),
        ("training", RETEST, "clear36", "after"),
        ("delay", LAG_CASES, "clear36", "lag36"),
    ):
        for case in cases:
            a, b = (lookup[case, n] for n in (first, second))
            ra, rb = (flights[case, n] for n in (first, second))
            assert all(
                ra[k] == rb[k]
                for k in ("initial", "gates", "mass", "gains", "wind", "delay", "radius")
            )
            common = min(a["passed"], b["passed"])
            same_steps = min(a["steps"], b["steps"])
            pairs.append(
                dict(
                    comparison=label,
                    case=case,
                    first=first,
                    second=second,
                    result_a=a["outcome"],
                    result_b=b["outcome"],
                    passed_a=a["passed"],
                    passed_b=b["passed"],
                    common=common,
                    margin_a=sum(a["margins"][:common]),
                    margin_b=sum(b["margins"][:common]),
                    shared_steps=same_steps,
                    changed_actions=sum(
                        x["action"] != y["action"] for x, y in zip(ra["steps"], rb["steps"])
                    ),
                    changed_scales=sum(
                        x["scales"] != y["scales"] for x, y in zip(ra["steps"], rb["steps"])
                    ),
                )
            )
    return pairs


def audit(folder, pack=False):
    base = end = _summary(read(SOURCE))
    train = []
    for case in TRAIN:
        start = end
        work = folder / str(case)
        end = check_training(work, "clear36", case, group_of(case), start, setup)
        r = read(work / "episode.json.gz")
        # 在线训练的实际执行轨迹另算净空，影子分支只用于核对反馈。
        metrics = replay(r, "online")
        train.append(
            dict(
                case=case,
                gates=len(r["gates"]),
                steps=r["steps"],
                outcome=r["outcome"],
                passed=metrics["passed"],
                min_margin=metrics["min_margin"],
                margins=metrics["margins"],
                windows=end["branches"] - start["branches"],
                updates=end["c_updates"] - start["c_updates"],
                cumulative=end["c_updates"],
                visits=end["visits"],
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
    expected = (
        {(i, "clear36") for i in CASES}
        | {(i, "turn36") for i in CONTROL}
        | {(i, "buffer36") for i in CONTROL}
        | {(i, "after") for i in RETEST}
        | {(i, "lag36") for i in LAG_CASES}
    )
    rows, lookup = [], {}
    for r in flights:
        arm = r["name"]
        if r["source"] == end["state_sha256"]:
            assert arm == "clear36"
            arm = "after"
        else:
            assert r["source"] == base["state_sha256"]
        key = (r["case"], arm)
        expected.remove(key)
        lookup[key] = r
        rows.append(replay(r, arm))
    assert not expected
    stats = describe(rows)
    for result in stats:
        print(
            result["arm"],
            result["gates"],
            result["goals"],
            "/",
            result["cases"],
            "passed",
            result["passed"],
        )
    for key, records in (
        ("summary", stats),
        ("episodes", rows),
        ("segments", segments(rows, lookup)),
        ("pairs", paired(rows, lookup)),
        ("training", train),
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
