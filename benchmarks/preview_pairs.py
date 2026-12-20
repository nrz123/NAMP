"""R150 配对比较。每个种子的四个任务整组重采样，保留共同的扰动幅度。"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight_trials import verify_csv
from experiments.preview import ARCHIVE, TASKS, TEST


def paired(rows):
    test = {(r["task"], int(r["case"])): r for r in rows if r["split"] == "test"}
    assert len(test) == len(TASKS) * len(TEST)
    for c in TEST:
        assert len({test[t, c]["amplitude"] for t in TASKS}) == 1
    # 使用同样的重采样序列，比较值为两组完整任务成功率之差。
    draws = np.random.default_rng(150).integers(len(TEST), size=(20000, len(TEST)))
    for left, right in [
        ("before", "original"),
        ("a", "original"),
        ("a", "before"),
        ("b", "before"),
        ("a", "b"),
        ("a", "greedy"),
        ("a", "look3"),
        ("a", "beam12"),
    ]:
        delta = np.array(
            [[int(test[t, c][left]) - int(test[t, c][right]) for t in TASKS] for c in TEST]
        )
        means = delta.mean(axis=1)[draws].mean(axis=1)
        low, high = np.quantile(means, [0.025, 0.975])
        yield dict(
            left=left,
            right=right,
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            ties=int((delta == 0).sum()),
            delta_pp=100 * delta.mean(),
            low_pp=100 * low,
            high_pp=100 * high,
        )


def rankings(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["task"], r["case"]].append(r)
    for (task, case), options in grouped.items():
        feasible = [r for r in options if int(r["viable"])]
        reps = [r for r in options if int(r["representative"])]
        (selected,) = [r for r in options if int(r["selected"])]
        assert len(reps) == 5 and feasible and not int(selected["viable"])
        q_best = max(float(r["q"]) for r in feasible)
        q_selected = float(selected["q"])
        yield dict(
            task=task,
            case=case,
            step=selected["step"],
            action=selected["action"],
            chosen_q=q_selected,
            best_viable_q=q_best,
            best_viable_rank=1 + sum(float(r["q"]) > q_best for r in options),
            chose_max=int(q_selected == max(float(r["q"]) for r in options)),
            missing_reps=sum(float(r["missing"]) > 0 for r in reps),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    for name, key, func in [("critical", "ranks", rankings), ("pairs", "contrasts", paired)]:
        with (args.folder / f"{name}.csv").open() as f:
            verify_csv(args.folder, key, list(func(csv.DictReader(f))), args.pack)
