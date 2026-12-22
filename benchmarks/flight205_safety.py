"""Post-hoc terminal categories. Count each pair once, including joint violations."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from benchmarks.flight197 import table
from experiments.flight205 import ROOT, TEST
from experiments.hover180 import read
from scenarios.flight203 import Flight


def outcome(f):
    x, y, z, r, p, w = f["log"][-1]["state"][:6]
    checks = [
        ("horizontal", x * x + y * y >= Flight.boundary_radius**2),
        ("height", abs(z) >= 1),
        ("tilt", r * r + p * p >= 0.75**2),
        ("yaw", abs(w) >= 1),
    ]
    failed = "+".join(k for k, v in checks if v)
    assert bool(failed) == (f["event"] == -1)
    return failed or ("success" if f["event"] == 1 else "timeout")


def run(root, write):
    counts = Counter()
    for c in TEST:
        group = read(root / "trials" / f"{c}.json.gz")
        for task, bank in group.items():
            for a, b in (("root", "guard"), ("root_mask", "guard_mask"), ("base", "guard")):
                counts[a, b, task, outcome(bank[a]), outcome(bank[b])] += 1
    rows = [
        dict(reference=a, trial=b, task=t, before=x, after=y, n=n)
        for (a, b, t, x, y), n in sorted(counts.items())
    ]
    with (root / "summary.csv").open(encoding="utf-8") as file:
        summary = {r["arm"]: r for r in csv.DictReader(file) if r["subset"] == "all"}
    for a, b in sorted({k[:2] for k in counts}):
        matched = [r for r in rows if (r["reference"], r["trial"]) == (a, b)]
        for label, arm in [("before", a), ("after", b)]:
            check = Counter()
            for r in matched:
                event = r[label]
                check[event if event in ("success", "timeout") else "unsafe"] += r["n"]
            assert check == {k: int(summary[arm][k]) for k in ("success", "unsafe", "timeout")}
    table(root / "safety.csv", rows, write)
    print("Paired terminal categories", len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    run(args.root, args.write)
