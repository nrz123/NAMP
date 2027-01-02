"""Link frozen-route diagnostics to actual closed-loop control on identical gusts."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight250_effects import read
from benchmarks.flight255_repeats import REPEATS, effects


def decision_key(r):
    return tuple(r[k] for k in ("scene", "seed", "task", "step"))


def key(r):
    return (*decision_key(r), r["draw"])


def discrimination(source, out):
    # Compare both policies on unseen future gusts even when we did not switch.
    diff = {
        decision_key(r): int(r["hits_1"]) - int(r["hits_0"])
        for r in read(source, "first")
        if r["reason"] == "tested" and not r["scene"].startswith("calm")
    }
    bins = defaultdict(list)
    for r in read(source, "pressure"):
        value = diff[decision_key(r)]
        a, b = int(r["base_event"] == "1"), int(r["other_event"] == "1")
        bins[value].append(
            dict(
                seed=int(r["seed"]),
                gain=b - a,
                switched=int(r["switched"]),
                Budget="success" if a else "miss",
                R255="success" if b else "miss",
            )
        )
    assert sum(map(len, bins.values())) == len(diff) * REPEATS
    summary = []
    for gap, rows in sorted(bins.items()):
        z = effects(rows)
        z["initial"] = z.pop("Budget")
        z["challenger"] = z.pop("R255")
        summary.append(
            dict(hit_difference=gap, switched=sum(r["switched"] for r in rows) // REPEATS, **z)
        )
    write(out / "signal.csv", summary)


def audit(source, out):
    held = {key(r): r for r in read(source, "pressure") if int(r["switched"])}
    results = read(source / "repeats", "episodes")
    counts = Counter()
    changes = []
    for r in results:
        original = held.pop(key(r))
        counts[int(original["gain"]), int(r["gain"])] += 1
        for arm in ("Budget", "R255"):
            before = int(original[arm] == "success")
            after = int(r[arm] == "success")
            changes.append(
                dict(
                    arm=arm,
                    seed=int(r["seed"]),
                    Budget=original[arm],
                    R255=r[arm],
                    gain=after - before,
                )
            )
    assert not held
    out.mkdir(exist_ok=True, parents=True)
    write(
        out / "followup.csv",
        [dict(held=h, replanned=q, count=counts[h, q]) for h in (-1, 0, 1) for q in (-1, 0, 1)],
    )
    summary = []
    for arm in ("Budget", "R255"):
        z = effects([r for r in changes if r["arm"] == arm])
        z["held"] = z.pop("Budget")
        z["replanned"] = z.pop("R255")
        summary.append(dict(arm=arm, **z))
    write(out / "replanning.csv", summary)
    discrimination(source, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    audit(args.source, args.output)
