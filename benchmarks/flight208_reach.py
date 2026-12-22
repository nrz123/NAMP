"""复验组的目标信号覆盖和独立物理可达性检查。只读取已结束的实验。"""

import argparse
from pathlib import Path

from benchmarks.flight197 import table
from experiments.flight203_feasible import witness
from experiments.flight208 import ROOT
from experiments.flight208_run import CONFIRM
from experiments.hover180 import read
from scenarios.flight203 import TASKS


def check(c, t, bank):
    log = bank["full"]["log"]
    hit = [i for i, r in enumerate(log) if r["probe"]["hit"]]
    earlier = log[: min(hit, default=len(log))]

    def coarse_only(r):
        # Both fine chains miss. A non-root coarse edge carries positive mass.
        return not any(part[0][0] > 0 for part in r["contacts"]) and any(
            mass > 0 and not root for part in r["contacts"] for mass, root, *_ in part[1:]
        )

    def reached(discrete):
        return int(witness(c, t, discrete)["event"] == 1)

    return dict(
        seed=c,
        task=t,
        continuous=reached(False),
        discrete=reached(True),
        full=int(bank["full"]["event"] == 1),
        k2=int(bank["k2"]["event"] == 1),
        fine=int(bank["fine"]["event"] == 1),
        fine_seen=int(bool(hit)),
        before=len(earlier),
        coarse_steps=sum(map(coarse_only, earlier)),
        coarse_flights=int(any(map(coarse_only, earlier))),
        k2_steps=sum("k2" in r["probe"]["trials"] for r in earlier),
    )


def run(root, write):
    cases = []
    for c in CONFIRM:
        trial = read(root / "trials" / f"{c}.json.gz")
        cases.extend(check(c, t, trial[t]) for t in TASKS)
    table(root / "reach.csv", cases, write)
    for task in TASKS:
        part = [r for r in cases if r["task"] == task]
        print(task, *(sum(r[k] for r in part) for k in list(part[0])[2:]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    run(a.root, a.write)
