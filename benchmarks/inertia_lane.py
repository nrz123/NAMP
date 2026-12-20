"""R146 新初态闭环核对。所有组共用原物理环境，锚点不进入外部评价。"""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import binomtest

from benchmarks.flight_comparison import holm
from benchmarks.flight_trials import verify_csv
from benchmarks.inertia import check_run
from benchmarks.inertia_exact import scalar_values, values
from benchmarks.inertia_follow import trajectory
from experiments.inertia import GROUPS, H, environment, group, read
from experiments.inertia_lane import ARMS, CASES, CONFIGS, RESULT, SOURCE, evaluate
from namp.training import _digest, _save

TESTS = (("lane", "base"), ("lane", "single"), ("lane", "greedy"), ("tight", "small"))


def reference(case, budget, scalar):
    env = environment(case)
    q, n = values(env, H)
    pruned, m = values(env, H, "bound")
    np.testing.assert_array_equal(q, pruned)
    if scalar:
        original, calls = scalar_values(env, H)
        np.testing.assert_array_equal(q, original)
        assert calls == n
    beam, b = values(env, H, "beam", budget)
    return dict(
        case=case,
        group=group(case),
        optimal=max(q),
        exhaustive=n,
        bound=m,
        beam=b,
        beam_loss=max(q) - q[np.argmax(beam)],
        beam_mae=float(np.mean(abs(q - beam))),
    )


def replay(arm, r, source, replan=False):
    case = r["case"]
    assert r["arm"] == ("full" if arm == "base" else arm)
    if arm != "greedy":
        check_run(r, source, cfg=CONFIGS[arm])
    # 若某步没有新增动力学调用，重新规划整条轨迹以确认缓存复用。
    if replan or arm == "greedy" or any(s["calls"] == 0 for s in r["steps"]):
        assert _digest(r) == _digest(evaluate(case, arm))
    series = trajectory(r)
    for s in series:
        # 内部评分使用不同奖励，只比较外部精确回报和物理事件。
        s.pop("mae")
        s["arm"] = arm
    first = series[0]
    loss = next((x["step"] for x in series if x["loss"]), None)
    restored = sum(x["recovery"] for x in series)
    goal = int(r["outcome"] == "goal")
    viable = int(first["optimal"] > 0)
    if not goal and viable:
        assert loss
    if goal and (not viable or loss):
        assert restored
    nonrep = sum(s["action"] not in [a for a, _ in s["candidates"][:9]] for s in r["steps"])
    return dict(
        arm=arm,
        case=case,
        group=group(case),
        goal=goal,
        outcome=r["outcome"],
        viable=viable,
        retained=int(viable and first["chosen"] > 0),
        optimal=first["optimal"],
        chosen=first["chosen"],
        regret=max(0.0, first["optimal"] - first["chosen"]),
        first_loss=loss,
        recoveries=restored,
        fitted=nonrep,
        first_calls=first["calls"],
        calls=sum(x["calls"] for x in series),
        steps=len(series),
    ), series


def summarize(episodes, arm, label):
    runs = [r for r in episodes if r["arm"] == arm and (label == "all" or r["group"] == label)]

    def total(k):
        return sum(r[k] for r in runs)

    n = len(runs)
    goals = total("goal")
    ci = binomtest(goals, n).proportion_ci(method="wilson")
    return dict(
        arm=arm,
        group=label,
        n=n,
        goals=goals,
        rate=goals / n,
        low=ci.low,
        high=ci.high,
        timeout=sum(r["outcome"] == "running" for r in runs),
        obstacle=sum(r["outcome"] == "obstacle" for r in runs),
        boundary=sum(r["outcome"] == "boundary" for r in runs),
        viable=total("viable"),
        retained=total("retained"),
        regret=mean(r["regret"] for r in runs),
        recovery=total("recoveries"),
        fitted=total("fitted"),
        steps=total("steps"),
        calls=total("calls"),
        mean_first=total("first_calls") / n,
        per_step=total("calls") / total("steps"),
        per_episode=total("calls") / n,
    )


def compare(episodes):
    index = {(r["arm"], r["case"]): r["goal"] for r in episodes}
    records = []
    for arm, other in TESTS:
        pairs = [(index[arm, c], index[other, c]) for c in CASES]
        w = pairs.count((1, 0))
        losses = pairs.count((0, 1))
        p = binomtest(w, w + losses).pvalue if w + losses else 1.0
        records.append(
            dict(
                arm=arm,
                other=other,
                only_arm=w,
                only_other=losses,
                both=pairs.count((1, 1)),
                neither=pairs.count((0, 0)),
                delta=(w - losses) / len(CASES),
                p=p,
            )
        )
    for row, p in zip(records, holm([r["p"] for r in records])):
        row["holm"] = p
    return records


def audit(folder, pack, scalar, replan):
    source = _digest(read(SOURCE))
    batches = {}
    for arm in ARMS:
        batch = (
            [read(folder / f"{arm}_{c}.json.gz") for c in CASES]
            if pack
            else read(folder / f"{arm}.json.gz")
        )
        assert [r["case"] for r in batch] == list(CASES)
        batches[arm] = batch
    episodes, steps, refs = [], [], []
    for i, c in enumerate(CASES):
        ref = reference(c, batches["lane"][i]["steps"][0]["calls"], scalar)
        refs.append(ref)
        for arm, batch in batches.items():
            r, path = replay(arm, batch[i], source, replan)
            assert ref["optimal"] == r["optimal"]
            episodes.append(r)
            steps.extend(path)
    stats = [summarize(episodes, a, g) for a in ARMS for g in ("all", *GROUPS)]
    tests = compare(episodes)
    for key, rows in (
        ("summary", stats),
        ("paired", tests),
        ("reference", refs),
        ("episodes", episodes),
        ("steps", steps),
    ):
        verify_csv(folder, key, rows, pack)
    if pack:
        for arm, batch in batches.items():
            _save(folder / f"{arm}.json.gz", batch)
    for r in stats[::4]:
        print(r["arm"], r["goals"], r["retained"], r["regret"], r["mean_first"])
    for r in tests:
        print(r["arm"], r["other"], r["only_arm"], r["only_other"], r["holm"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=RESULT)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--scalar", action="store_true")
    parser.add_argument("--replan", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack, args.scalar, args.replan)
