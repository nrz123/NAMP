"""重放 R144 的全部轨迹并核对配对设计、计费与精确检验。"""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import binomtest

from benchmarks.flight_clearance import measure
from benchmarks.flight_trials import check_spec, check_state, verify_csv
from experiments.continuation import read
from experiments.flight_comparison import CASES, PLANNERS, SAMPLERS, SOURCE, environment
from experiments.shooting import HORIZON, ROUNDS, simulate
from namp.training import _digest, _save, _summary

ARCHIVE = SOURCE.parents[2] / "navigation144"
ARMS = PLANNERS + SAMPLERS
TESTS = ("single", "cem960", "mppi960")


def replay(row, source):
    case, arm = row["case"], row["arm"]
    env, cfg = environment(case, arm)
    check_spec(env, row)
    assert row["name"] == "lag36"
    assert row["source"] == (source if arm in PLANNERS else None)
    states = []
    for step in row["steps"]:
        assert step["calls"] > 0
        if arm in PLANNERS:
            assert len(step["scales"]) == cfg.max_scales - 1
            assert (
                cfg.value_iterations
                <= step["iterations"]
                <= cfg.value_iterations + cfg.root_extra_iterations
            )
        else:
            samples = int(arm.removeprefix("cem").removeprefix("mppi"))
            assert ROUNDS * samples <= step["calls"] <= HORIZON * ROUNDS * samples
        states.append(check_state(env, step))
    assert row["calls"] == sum(s["calls"] for s in row["steps"])
    return measure(env, row, states, arm)


def summary(arm, runs, gates):
    if gates:
        runs = [r for r in runs if r["gates"] == gates]
    n = len(runs)
    count = Counter(r["reason"] for r in runs)
    goals = count["goal"]
    interval = binomtest(goals, n).proportion_ci(method="wilson")
    steps = sum(r["steps"] for r in runs)
    calls = sum(r["calls"] for r in runs)
    return dict(
        arm=arm,
        gates=gates or "all",
        cases=n,
        goals=goals,
        rate=goals / n,
        lower=interval.low,
        upper=interval.high,
        center=count["center"],
        radius=count["radius"],
        sweep=count["sweep"],
        boundary=count["boundary"],
        passed=sum(r["passed"] for r in runs),
        scheduled=sum(r["gates"] for r in runs),
        mean_fraction=mean(r["passed"] / r["gates"] for r in runs),
        safe8=sum(r["reason"] == "goal" and r["min_margin"] >= 0.08 for r in runs),
        calls=calls,
        steps=steps,
        calls_per_step=calls / steps,
    )


def holm(values):
    """按原假设顺序返回调整后的 p 值。"""
    output = [0.0] * len(values)
    last = 0.0
    for j, i in enumerate(np.argsort(values)):
        last = max(last, min(1.0, (len(values) - j) * values[i]))
        output[i] = last
    return output


def compare(rows):
    results = []
    # 统计方向均为完整 NAMP 减去对照。每条赛道只计一次。
    for arm in TESTS + ("cem96", "mppi96"):
        pairs = [(rows["namp", i], rows[arm, i]) for i in CASES]
        goal = [int(a["reason"] == "goal") - int(b["reason"] == "goal") for a, b in pairs]
        delta = [a["passed"] - b["passed"] for a, b in pairs]
        wins, losses = goal.count(1), goal.count(-1)
        p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
        results.append(
            dict(
                other=arm,
                namp_only=wins,
                other_only=losses,
                both=sum(a["reason"] == b["reason"] == "goal" for a, b in pairs),
                neither=sum(a["reason"] != "goal" and b["reason"] != "goal" for a, b in pairs),
                rate_difference=mean(goal),
                p=p if arm in TESTS else None,
                p_holm=None,
                more=sum(v > 0 for v in delta),
                same=delta.count(0),
                fewer=sum(v < 0 for v in delta),
                fraction_delta=mean(v / a["gates"] for v, (a, _) in zip(delta, pairs)),
            )
        )
    primary = results[: len(TESTS)]
    for row, p in zip(primary, holm([r["p"] for r in primary])):
        row["p_holm"] = p
    return results


def audit(folder, pack=False, recompute=False):
    source = _summary(read(SOURCE))["state_sha256"]
    rows = {}
    batches = {}
    for arm in ARMS:
        flights = (
            [read(folder / f"{arm}_{i}.json.gz") for i in CASES]
            if pack
            else read(folder / f"{arm}.json.gz")
        )
        assert [r["case"] for r in flights] == list(CASES)
        for r in flights:
            assert r["arm"] == arm
            # 重新生成场景并核对所有规格，确保同种子使用相同初态、航道与风场。
            rows[arm, r["case"]] = replay(r, source)
            if recompute and arm in SAMPLERS:
                assert _digest(r) == _digest(simulate(r["case"], arm))
        batches[arm] = flights
    stats = [summary(a, [rows[a, i] for i in CASES], n) for a in ARMS for n in (0, 6, 8, 10)]
    pairs = compare(rows)
    for name, data in (
        ("episodes", list(rows.values())),
        ("summary", stats),
        ("paired", pairs),
    ):
        verify_csv(folder, name, data, pack)
    if pack:
        for arm, batch in batches.items():
            _save(folder / f"{arm}.json.gz", batch)
    for s in stats[::4]:
        print(s["arm"], s["goals"], s["passed"], round(s["calls_per_step"]))
    for s in pairs:
        print(s["other"], s["namp_only"], s["other_only"], s["p_holm"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument(
        "--recompute", action="store_true", help="重新运行全部采样控制基线并逐条核对"
    )
    args = parser.parse_args()
    audit(args.folder, args.pack, args.recompute)
