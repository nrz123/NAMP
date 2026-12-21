"""利用 D 组不足双档必回退的规则，事后计算等动作轨迹可达到的较低计费。"""

import argparse
from pathlib import Path
from statistics import mean

from experiments.gate173 import ARCHIVE, CAP, NEW, WINDOW, base, checked

from .flight_trials import verify_csv
from .horizon_paths import CODES
from .learning import exact
from .return_trace import loss, optimal


def bill(log, cap, skip):
    """处理上限不足时只回放可完成的分支。D 未完成两档时必取 A。"""
    assert log["base"] <= cap <= CAP
    remaining = cap - log["base"]
    completed = 0
    if not skip or len(log["items"]) == 2:
        for z in log["items"]:
            take = min(z["cost"], remaining)
            remaining -= take
            if take < z["cost"] or z["status"] == "limit":
                break
            completed += 1
    key = "D" if completed == 2 else "A"
    j = log["choices"][key]
    return log["rows"][j]["action"], cap - remaining, completed


def threshold(log):
    """维持该步同一连续动作所需的最低上限，不向决策器泄露未来开销。"""
    rows, ch = log["rows"], log["choices"]
    if rows[ch["A"]]["action"] == rows[ch["D"]]["action"]:
        return log["base"]
    assert len(checked(rows, log["items"])) == 2
    return log["base"] + sum(z["cost"] for z in log["items"])


def audit(folder, pack):
    logs = []
    same = []
    for i in range(len(NEW) // 2):
        for r in base.read(folder / f"batch_{i:02}.json.gz"):
            if r["arm"] == "D":
                logs.extend(zip(r["logs"], r["steps"], strict=True))
            if r["arm"] == "A":
                for t, z in enumerate(r["logs"], 1):
                    if t in WINDOW:
                        same.append((z, tuple(r["steps"][t - 2]["state"])))
    minimum = max(threshold(z) for z, step in logs)
    assert minimum <= CAP
    if minimum > max(z["base"] for z, step in logs):
        assert any(bill(z, minimum - 1, True)[0] != step["action"] for z, step in logs)
    rows = []
    for cap, skip in ((CAP, False), (CAP, True), (minimum, True)):
        costs = []
        for z, step in logs:
            a, c, _ = bill(z, cap, skip)
            assert a == step["action"] and c <= step["cost"]
            if not skip:
                assert c == step["cost"]
            costs.append(c)
        rows.append(
            dict(
                cap=cap,
                skip=int(skip),
                steps=len(logs),
                calls=sum(costs),
                saved=sum(step["cost"] for z, step in logs) - sum(costs),
                peak=max(costs),
            )
        )
    verify_csv(folder, "same_actions", rows, pack)
    q = exact()
    budget = []
    for cap in (1000, 2000, 3000, 4000):
        if any(z["base"] > cap for z, s in same):
            continue
        data = []
        for z, s in same:
            a, c, n = bill(z, cap, True)
            j = CODES.index(base.command(a))
            data.append(
                dict(hit=optimal(q[s], j), loss=loss(q[s], j), calls=c, complete=int(n == 2))
            )
        budget.append(
            dict(
                cap=cap,
                n=len(data),
                hits=sum(x["hit"] for x in data),
                completed=sum(x["complete"] for x in data),
                cost=round(mean(x["calls"] for x in data), 6),
                regret=round(mean(x["loss"] for x in data), 12),
            )
        )
    verify_csv(folder, "budget", budget, pack)
    print(rows, budget)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)
