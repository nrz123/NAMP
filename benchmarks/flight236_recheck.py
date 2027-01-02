"""Re-run the known R236-A losses to reserve. Retrospective diagnosis only."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight236 import COLUMNS, DESIGNS, planned
from benchmarks.flight236_summary import verify
from experiments.hover181_warm import preload


def cases(folder):
    for scene, (cls, _, _) in DESIGNS.items():
        starts = defaultdict(lambda: defaultdict(list))
        with (folder / f"confirm_{scene}.csv").open(newline="") as fp:
            for r in csv.DictReader(fp):
                starts[int(r["seed"]), r["task"]][r["arm"]].append(r)
        for (seed, task), arms in starts.items():
            a, b = arms["R236-A"], arms["reserve"]
            if a[-1]["event"] == "1" or b[-1]["event"] != "1":
                continue
            for old, ref in zip(a, b):
                u = " ".join(f"{float(x):g}" for x in ref["action"].split())
                if old["action"] != u:
                    yield scene, cls, seed, task, old
                    break


def run(folder, root, parity):
    preload()
    base = restore(root, 226101 + parity)
    for scene, cls, seed, task, old in cases(folder):
        if (seed - 1) % 2 != parity:
            continue
        rows = list(planned(base, scene, cls, seed, task, "R236-G"))
        for r in rows:
            yield {k: r.get(k, "") for k in COLUMNS}


def audit(folder, files):
    groups = defaultdict(list)
    for file in files:
        with file.open(newline="") as fp:
            for r in csv.DictReader(fp):
                assert r["arm"] == "R236-G"
                groups[r["scene"], int(r["seed"]), r["task"]].append(r)
    for scene, cls, seed, task, old in cases(folder):
        seq = groups.pop((scene, seed, task))
        outcome, _ = verify(scene, cls, seed, task, "R236-G", seq)
        mode = next(
            k for k in ("prefix", "refreshed", "proposed", "tight", "no_hit") if old[k] == "1"
        )
        print(
            scene,
            seed,
            task,
            "first different step",
            old["step"],
            mode,
            "repair",
            old["repair_selected"],
            "retest",
            outcome,
        )
    assert not groups


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--parity", type=int, choices=(0, 1))
    args = ap.parse_args()
    folder = Path(__file__).resolve().parents[1] / "portability236"
    if args.parity is None:
        audit(folder, args.paths)
    else:
        out = csv.DictWriter(sys.stdout, fieldnames=COLUMNS, lineterminator="\n")
        out.writeheader()
        out.writerows(run(folder, args.paths[0], args.parity))
