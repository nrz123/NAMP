"""对齐首次调档分歧与固定实际扰动下最早失去安全续路的动作。仅用于事后解释。"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

from experiments.gate173 import ARCHIVE

from .flight_trials import verify_csv


def audit(folder, pack):
    def read(name):
        with (folder / f"{name}.csv").open(encoding="utf-8") as file:
            return list(csv.DictReader(file))

    steps = {(r["case"], r["stream"], r["arm"], r["step"]): r for r in read("trajectory")}
    groups = defaultdict(list)
    for r in read("first_changes"):
        a, b = r["contrast"].split("-")
        t = r["step"]
        if not t:
            status = "same"
        else:
            x, y = [steps[r["case"], r["stream"], k, t] for k in (a, b)]
            assert x["viable"] == y["viable"]
            assert r["left"] == x["cmd"] and r["right"] == y["cmd"]
            for side, row in [("left", x), ("right", y)]:
                assert int(r["tape_" + side]) == int(row["viable"]) - int(row["lost"])
            if x["viable"] == "0":
                status = "already_lost"
            else:
                status = {
                    ("0", "0"): "both_lose",
                    ("1", "0"): "left_only",
                    ("0", "1"): "right_only",
                    ("1", "1"): "both_keep",
                }[r["tape_left"], r["tape_right"]]
        groups[r["contrast"], status].append(r)
    result = []
    for (contrast, status), rows in sorted(groups.items()):
        result.append(
            dict(
                contrast=contrast,
                status=status,
                n=len(rows),
                median_step=median(int(r["step"]) for r in rows) if status != "same" else None,
                left_success=sum(int(r["left_success"]) for r in rows),
                right_success=sum(int(r["right_success"]) for r in rows),
            )
        )
    verify_csv(folder, "timing", result, pack)
    phases = []
    for arm in "ABCDE":
        for lo, hi in [(1, 5), (6, 8), (9, 10), (11, 16), (17, 24)]:
            data = [r for r in steps.values() if r["arm"] == arm and lo <= int(r["step"]) <= hi]
            phases.append(
                dict(
                    arm=arm,
                    start=lo,
                    end=hi,
                    n=len(data),
                    **{
                        k: sum(r["completed"] == str(i) for r in data)
                        for i, k in enumerate(("zero", "one", "two"))
                    },
                    **{
                        k: sum(int(r[k]) for r in data)
                        for k in ("extra", "limited", "switch", "lost")
                    },
                )
            )
    verify_csv(folder, "phases", phases, pack)
    print("timing", len(result), "phases", len(phases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)
