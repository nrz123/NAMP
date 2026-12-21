"""对照 R172 事后回放与 R173 新样本，不合并两批数据或重新拟合。"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from experiments.gate173 import ARCHIVE
from experiments.schedule172 import ARCHIVE as PRIOR

from .flight_trials import verify_csv


def grouped(folder):
    data = defaultdict(dict)
    with (folder / "offline.csv").open(encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            key = (int(r["case"]), r["stream"], int(r["step"]))
            assert r["arm"] not in data[key]
            data[key][r["arm"]] = r
    return data


def audit(folder, pack):
    old, new = grouped(PRIOR), grouped(folder)
    assert not {k[0] for k in old}.intersection(k[0] for k in new)
    result = []
    for group, data in [("R172", old), ("R173", new)]:
        rows = []
        for z in data.values():
            a, b, c = (z[k] for k in "ABC")
            if group == "R172":
                n = int(b["count"])
                assert n == int(c["count"])
                chosen = c if n == 2 else b
            else:
                n = int(b["completed"])
                chosen = c
                assert n == 2 or chosen["cmd"] == b["cmd"]
            rows.append((n, a, b, chosen))
        for n in ("all", 0, 1, 2):
            subset = [r for r in rows if n == "all" or r[0] == n]
            for i, k in enumerate("ABC", 1):
                items = [r[i] for r in subset]
                result.append(
                    dict(
                        group=group,
                        completed=n,
                        arm=k,
                        n=len(items),
                        hit=sum(int(r["hit"]) for r in items),
                        regret=round(mean(float(r["regret"]) for r in items), 10)
                        if items
                        else None,
                    )
                )
    assert (
        next(
            r["hit"]
            for r in result
            if r["group"] == "R172" and r["completed"] == "all" and r["arm"] == "C"
        )
        == 101
    )
    verify_csv(folder, "history", result, pack)
    print("history", len(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)
