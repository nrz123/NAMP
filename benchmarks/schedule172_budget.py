"""探索性预算敏感性。只读取原决策中预算内完成的前缀，不改变闭环。"""

import argparse
from pathlib import Path
from statistics import mean

from experiments.schedule172 import ARCHIVE, CAP, NEW, WINDOW, base, checked

from .flight_trials import verify_csv
from .horizon_paths import CODES
from .learning import exact
from .return_trace import loss, optimal


def truncate(log, arm, cap):
    # 当前分支的耗费超过剩余调用数时，原规则整项回退到上次执行选择。
    assert log["base"] <= cap <= CAP
    data = log[arm]
    paid = log["base"]
    n = 0
    for z in data["items"]:
        paid += z["cost"]
        if paid > cap or z["status"] == "limit":
            paid = cap
            break
        n += 1
    j = data["leaders"][n]
    done = checked(log["rows"], data["items"][:n])
    cmd = log["rows"][j]["cmd"]
    if cap == CAP:
        assert j == log["choices"][arm] and paid == log["base"] + sum(
            t["cost"] for t in data["items"]
        )
    return cmd, paid, done


def audit(folder, pack):
    q = exact()
    logs = []
    for i in range(len(NEW) // 2):
        for r in base.read(folder / f"batch_{i:02}.json.gz"):
            if r["arm"] == "A":
                for t, log in enumerate(r["logs"], 1):
                    if t in WINDOW:
                        logs.append((log, q[tuple(r["steps"][t - 2]["state"])]))
    # 保持各行样本完全相同。小于某一主规划所需调用的上限不列入对照。
    result = []
    for cap in (1000, 2000, 3000, 4000):
        if any(log["base"] > cap for log, ref in logs):
            continue
        for arm in "DR":
            rows = []
            for log, ref in logs:
                cmd, paid, done = truncate(log, arm, cap)
                j = CODES.index(cmd)
                rows.append(
                    dict(
                        hit=optimal(ref, j),
                        regret=loss(ref, j),
                        count=len(done),
                        paid=paid,
                        coverage=int(any(optimal(ref, CODES.index(c)) for c in done)),
                        outside=int(cmd not in done),
                    )
                )
            result.append(
                dict(
                    cap=cap,
                    arm=arm,
                    n=len(rows),
                    **{k: round(float(mean(x[k] for x in rows)), 12) for k in rows[0]},
                )
            )
    verify_csv(folder, "budget", result, pack)
    print("budget", len(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)
