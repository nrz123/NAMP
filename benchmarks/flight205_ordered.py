"""One ordered fine-action trace shared by both arms. No planner calls or feedback."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight197 import table
from benchmarks.flight198_motion import cell
from benchmarks.flight204_motion import compress, ordinary
from benchmarks.flight204_span import command_states, map_word
from experiments.flight205 import ROOT, TEST
from experiments.hover180 import read
from namp.coordinates import FineFrame
from scenarios.flight203 import TASKS, Flight


def first_extra(e, frame, path, states, k):
    """Continue only after the full ordinary fine trace, including trailing stays."""
    a = path["modal"][k][3]
    target = tuple(path["modal"][k][0])
    s = states[-1].copy()
    origin = cell(frame, path["exp"], s)
    assert target != origin and path["modal"][k][1] == 0
    for t in range(len(states), e.limit):
        s = np.asarray(e.transition(s, a))
        s[6:9] += e.wind[t]
        dst = cell(frame, path["exp"], s)
        if e.event(s):
            return 0
        if dst != origin:
            return t + 1 - len(states) if dst == target else 0
    return 0


def inspect_pair(e, frame, fine, states, controls):
    exp = next(iter(controls.values()))["exp"]
    word = map_word(ordinary(fine), exp)
    exits = compress(word)
    ok = 0
    for i, s in enumerate(states, 1):
        if cell(frame, exp, s) != word[i]:
            break
        ok = i
    times = []
    prev = 0
    for i, (t, _) in enumerate(exits, 1):
        times.append(
            dict(edge=i, depart=prev, arrive=t, duration=t - prev, wind_match=int(t <= ok))
        )
        prev = t
    for arm, path in controls.items():
        assert path["exp"] == exp and word[0] == tuple(path["root"])
        target = ordinary(path)[1:]
        matched = confirmed = verified_time = 0
        for (t, point), y in zip(exits, target):
            if point != y:
                break
            matched += 1
            if t <= ok:
                confirmed += 1
                verified_time = t
        for row in times:
            row[arm] = int(row["edge"] <= matched)
        all_matched = bool(exits and matched == len(exits))
        possible = all_matched and len(target) > matched
        full = ok == len(word) - 1 and bool(exits)
        trial = possible and full and len(states) < e.limit
        extra = first_extra(e, frame, path, states, matched) if trial else 0
        yield (
            arm,
            dict(
                paths=1,
                lower=len(word) - 1,
                exits=len(exits),
                matched=matched,
                confirmed=confirmed,
                confirmed_time=verified_time,
                all_matched=int(all_matched),
                continues=int(possible),
                full_physical=int(full),
                tested=int(trial),
                extra_confirmed=int(extra > 0),
                extra_time=extra,
                borrowed=int(trial and path["modal"][matched][-1]),
                borrowed_confirmed=int(extra > 0 and path["modal"][matched][-1]),
            ),
            times,
        )


def run(root, write, seeds=TEST):
    total = defaultdict(Counter)
    times = []
    for c in seeds:
        data = read(root / "trials" / f"{c}.json.gz")
        for task in TASKS:
            item = data[task]
            e = Flight(c, task)
            frame = FineFrame(*item["base"]["frame"])
            ref = item["root"]["initial"]
            lock = item["root"]["locked"]["initial"]
            fixed = item["fixed"]
            assert fixed["root"]["levels"][0] == ref[0][0] == lock[0][0]
            for i, (before, after) in enumerate(zip(ref, lock, strict=True)):
                states = command_states(e, before[0])
                # Hold the reference controls even on later passes whose fine chain adapts.
                tests = [
                    (str(j), dict(root=a, guard=b))
                    for j, (a, b) in enumerate(zip(before[1:], after[1:], strict=True), 1)
                ]
                if i == 0:
                    tests.append(("fixed", {a: v["levels"][1] for a, v in fixed.items()}))
                for level, controls in tests:
                    for arm, counts, records in inspect_pair(
                        e, frame, before[0], states, controls
                    ):
                        total[level, arm].update(counts)
                    if level == "fixed":
                        times.extend(dict(seed=c, task=task, **row) for row in records)
    for (level, arm), counts in total.items():
        for key in ("paths", "lower", "exits", "full_physical"):
            assert counts[key] == total[level, "root"][key]
        assert counts["extra_confirmed"] <= counts["tested"] <= counts["continues"]
        assert counts["confirmed"] <= counts["matched"] <= counts["exits"]
    rows = [dict(level=k, arm=a, **s) for (k, a), s in total.items()]
    assert len(times) == total["fixed", "root"]["exits"]
    if seeds == TEST:
        with (root / "depths.csv").open(encoding="utf-8") as f:
            for x in csv.DictReader(f):
                if x["level"] == "fixed" or x["arm"] == "root" and x["level"].isdigit():
                    row = total[x["level"], x["arm"]]
                    assert row["confirmed_time"] == int(x["verified_lower"])
                    assert row["confirmed"] == int(x["verified_jumps"])
                    assert row["continues"] == int(x["continues"])
    table(root / "ordered.csv", rows, write)
    table(root / "exits.csv", times, write)
    print("Ordered replay", len(times), "fixed exits and", len(rows), "summary rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    run(args.root, args.write)
