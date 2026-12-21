"""将首次完成双档比较与本轨迹第一次失去安全后缀对齐。"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

from experiments.budget174 import ARCHIVE

from .flight_trials import verify_csv


def audit(folder, pack):
    groups = defaultdict(list)
    with (folder / "trajectory.csv").open(encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            groups[r["arm"], r["case"], r["stream"]].append(r)
    first = []
    for (arm, case, stream), steps in groups.items():
        assert list(range(1, 1 + len(steps))) == [int(r["step"]) for r in steps]

        def find(name):
            return next((int(r["step"]) for r in steps if int(r[name])), None)

        lost = find("lost")
        assert steps[0]["viable"] == "1"
        for key in ("pair", "full"):
            t = find(key)
            state = (
                "none"
                if not t
                else "before"
                if not lost or t < lost
                else "at"
                if t == lost
                else "late"
            )
            if t:
                assert int(steps[t - 1]["viable"]) == (state != "late")
            first.append(
                dict(
                    arm=arm,
                    case=case,
                    stream=stream,
                    criterion=key,
                    first=t,
                    loss=lost,
                    when=state,
                    decision_changed=int(steps[t - 1]["switch"]) if t else None,
                    depth=int(steps[t - 1]["depth"]) if t else None,
                    success=int(lost is None),
                )
            )
    # 只比较共同历史下首次物理分歧。判别是否沿用当时主规划的调档量。
    changes = defaultdict(list)
    with (folder / "first_changes.csv").open(encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            if not r["step"] or r["same_history"] != "1":
                continue
            left, right = r["contrast"].split("-")
            x, y = [
                groups[a, r["case"], r["stream"]][int(r["step"]) - 1] for a in (left, right)
            ]
            assert x["cmd"] != y["cmd"] and x["cmd"] == r["left"] and y["cmd"] == r["right"]
            which = (
                "left_base"
                if x["switch"] == "0"
                else "right_base"
                if y["switch"] == "0"
                else "neither"
            )
            assert int(x["switch"]) + int(y["switch"]) > 0
            changes[r["contrast"], which].append((r, x, y))
    explain = []
    for (contrast, kind), rows in sorted(changes.items()):
        explain.append(
            dict(
                contrast=contrast,
                base_choice=kind,
                n=len(rows),
                left_zero=sum(x["completed"] == "0" for _, x, y in rows),
                right_one=sum(y["completed"] == "1" for _, x, y in rows),
                viable=sum(int(r["viable"]) for r, _, _ in rows),
                left_success=sum(int(r["left_success"]) for r, _, _ in rows),
                right_success=sum(int(r["right_success"]) for r, _, _ in rows),
            )
        )
    verify_csv(folder, "forks", explain, pack)
    verify_csv(folder, "window", first, pack)
    summary = []
    for arm in "ABCDE":
        for key in ("pair", "full"):
            data = [r for r in first if r["arm"] == arm and r["criterion"] == key]
            observed = [r for r in data if r["first"]]
            assert len(data) == 64
            summary.append(
                dict(
                    arm=arm,
                    criterion=key,
                    n=len(data),
                    observed=len(observed),
                    median=median(r["first"] for r in observed) if observed else None,
                    **{
                        k: sum(r["when"] == k for r in data)
                        for k in ("before", "at", "late", "none")
                    },
                    changed=sum(r["decision_changed"] for r in observed),
                    success_after=sum(r["success"] for r in observed),
                )
            )
    verify_csv(folder, "window_summary", summary, pack)
    print("window", len(first))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)
