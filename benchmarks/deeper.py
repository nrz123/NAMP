"""重放 R135 动作，核对每次迭代的实际深度、续训记录和冻结评测。"""

import argparse
import csv
import sys
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean

from benchmarks.continuation import check_frozen, summary
from benchmarks.navigation import check_episode, steps
from experiments.continuation import RESULT, read
from experiments.deeper import COUNT, DEEP, FIRST
from namp import FixedConfig as Config
from namp.training import _digest, _summary


def check_training(rows, start, end, config=DEEP, first=FIRST, count=COUNT):
    assert [r["case"] for r in rows] == list(range(first, first + count))
    previous = _summary(start)
    for row in rows:
        check_episode(row, config)
        info = row["training"]
        assert info["loaded"] and info["before"] == previous
        after = info["after"]
        assert after["branches"] - previous["branches"] == len(row["windows"])
        assert after["c_updates"] - previous["c_updates"] == sum(
            w["c_updates"] for w in row["windows"]
        )
        # 有些动作在第三次粗化前已触及所有维度的上限。按实际方向记录核对访问增量。
        visits = sum(
            2 * int(w["pair"] is not None) if config.paired_feedback else w["credits"]
            for w in row["windows"]
        )
        assert isclose(after["visits"] - previous["visits"], visits, abs_tol=1e-8)
        assert row["metrics"]["complete_iterations"] == sum(
            len(s["passes"]) for s in steps(row)
        )
        assert row["metrics"]["direction_searches"] == row["steps"]
        for window in row["windows"]:
            assert window["credits"] == sum(
                len(s["passes"][0]["path"]) for s in window["steps"]
            )
        for step in steps(row):
            for i, record in enumerate(step["passes"]):
                assert record["priors"] == (len(record["path"]) if i == 0 else 0)
                assert len(record["depths"]) == len(record["nodes"]) == len(record["path"]) + 1
                assert all(0 <= d <= config.depth for d in record["depths"])
                assert record["nodes"][0] <= config.budget_cap
        previous = after
    assert previous == _summary(end)


def audit(folder):
    start, end = [read(path / "base.json.gz") for path in (RESULT, folder)]
    rows = read(folder / "base_episodes.json.gz")
    check_training(rows, start, end)
    decisions = [s for row in rows for s in steps(row)]
    depths = Counter(d for s in decisions for p in s["passes"] for d in p["depths"])
    print(
        "实际步数", len(decisions), "各深度链数", dict(sorted(depths.items())), file=sys.stderr
    )
    print(
        "在线过门数", [sum(r["steps"] > k for r in rows) for k in (5, 11, 17)], file=sys.stderr
    )

    # 相同的留出初态，先只换搜索配置，再只换学习存档。
    results = []
    for name, path, state, config in (
        ("original", RESULT / "after.json.gz", start, Config(verify_unknown=True)),
        ("before", folder / "before.json.gz", start, DEEP),
        ("after", folder / "after.json.gz", end, DEEP),
    ):
        frozen = read(path)
        check_frozen(frozen, _digest(state), config)
        stats = summary(name, frozen)
        final = [step["reach"][-1] for r in frozen for step in r["steps"]]
        stats.update(
            decisions=len(final),
            four_scales=sum(len(levels) == 4 for levels in final),
            mean_fine_depth=mean(levels[0]["depth"] for levels in final),
            max_depth=max(level["depth"] for levels in final for level in levels),
        )
        results.append(stats)
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=RESULT.parent / "navigation135")
    audit(parser.parse_args().folder)
