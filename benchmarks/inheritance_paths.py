"""把 R168 退出图的实际最终动作与 R167 同状态的逆向改选路径对齐。"""

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import mean

from experiments.inheritance_audit import ARCHIVE, PRIOR

from .flight_trials import verify_csv


def data(folder, key):
    with (folder / f"{key}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def audit(folder, pack):
    flips = {
        (r["case"], r["stream"], r["it"]): r
        for r in data(PRIOR, "switches")
        if r["group"] == "matched" and r["arm"] == "C" and int(r["reachable"])
    }
    records = []
    for r in data(folder, "decisions"):
        if r["arm"] != "C" or not int(r["all_out"]):
            continue
        row = dict(
            case=r["case"],
            stream=r["stream"],
            step=r["step"],
            last=r["last"],
            end=r["n"],
            hit=r["last_hit"],
            doomed=r["doomed"],
            risk=r["risk"],
            last_q=r["last_q"],
            q=r["q"],
            last_failure=r["last_fail"],
            failure=r["fail"],
            fine=round(float(r["fail"]) - float(r["coarse"]), 11),
            same_q=None,
            same_failure=None,
            restored=int(r["backup_winner"] != r["final"] and r["q_winner"] == r["final"]),
            layer=None,
            before=None,
            after=None,
            old_safe=None,
            new_safe=None,
        )
        if r["last"]:
            row["same_q"] = int(abs(float(r["q"]) - float(r["last_q"])) < 1e-9)
            row["same_failure"] = int(abs(float(r["fail"]) - float(r["last_fail"])) < 1e-9)
            assert int(r["last"]) < int(r["n"])
        if int(r["case"]) < 168000 and float(r["last_hit"]) > 0:
            z = flips.get((r["case"], r["stream"], r["last"]))
            if z:
                for k in ("layer", "before", "after", "old_safe", "new_safe"):
                    row[k] = z[k]
        records.append(row)
    verify_csv(folder, "paths", records, pack)
    for new in (False, True):
        sample = [r for r in records if (int(r["case"]) >= 168000) == new]
        hit = [r for r in sample if r["hit"] and float(r["hit"]) > 0]
        print(
            "new" if new else "matched",
            len(sample),
            Counter(r["last"] for r in sample),
            Counter(r["same_q"] for r in sample),
            Counter(r["same_failure"] for r in sample),
        )
        print(
            len(hit),
            Counter(r["layer"] for r in hit),
            Counter((r["old_safe"], r["new_safe"]) for r in hit),
            mean(float(r["failure"]) for r in hit),
            sum(int(r["doomed"]) for r in hit),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)
