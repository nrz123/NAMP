"""非顺向起飞的接管诊断。相同时钟比较原版前缀和零指令前缀。"""

import argparse
from copy import copy
from pathlib import Path

import numpy as np

from benchmarks.flight197 import table
from benchmarks.flight208_stats import intervals
from experiments.flight203_feasible import feedback
from experiments.flight208 import ROOT
from experiments.flight208_run import CONFIRM
from experiments.hover180 import read
from scenarios.flight203 import Flight

TASKS = ("still", "cross", "reverse")


def finish(source):
    # 风扰只读，物理状态与时钟独立。保留原来时限，已结束的轨迹直接返回终局。
    e = copy(source)
    e.s = source.s.copy()
    while e.steps < e.limit and not e.event(e.s):
        a = feedback(e)
        assert np.max(np.abs(a)) <= 1
        e.step(a)
    return e.event(e.s)


def handover(seed, task, trial):
    main = Flight(seed, task)
    coast = Flight(seed, task)
    assert np.array_equal(main.wind, coast.wind)
    seen = False
    for step in range(9):
        if step:
            if not main.event(main.s):
                r = trial["log"][step - 1]
                main.step(r["action"])
                assert np.array_equal(main.s, r["state"])
                seen |= r["probe"]["hit"] or any(
                    mass > 0 for part in r["contacts"] for mass, *_ in part
                )
            if not coast.event(coast.s):
                coast.step(np.zeros(4))
        x, y = finish(main), finish(coast)
        assert (step or x == y) and main.steps <= step and coast.steps <= step
        yield dict(
            seed=seed,
            task=task,
            step=step,
            terminal=int(bool(main.event(main.s))),
            positive_prefix=int(seen),
            event=x,
            success=int(x == 1),
            neutral_event=y,
            neutral_success=int(y == 1),
        )


def run(root, write):
    result = []
    for c in CONFIRM:
        data = read(root / "trials" / f"{c}.json.gz")
        for task in TASKS:
            result.extend(handover(c, task, data[task]["full"]))
    table(root / "prefix.csv", result, write)
    summary = []
    for task in TASKS:
        for i in range(9):
            rows = [r for r in result if r["task"] == task and r["step"] == i]
            assert len(rows) == len(CONFIRM)
            diff = [(r["seed"], [r["success"] - r["neutral_success"]]) for r in rows]
            counts = {
                k: sum(r[k] for r in rows)
                for k in ("success", "neutral_success", "positive_prefix", "terminal")
            }
            summary.append(
                dict(task=task, step=i, **counts, **intervals("confirm", diff, ("delta",)))
            )
    table(root / "prefix_summary.csv", summary, write)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    run(a.root, a.write)
