"""Cross-score old and new closed-loop paths to separate a changed objective from motion."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight241 import ARMS, SEEDS, STRESS
from benchmarks.flight241_summary import MATCH


def read(folder, name):
    with (folder / (name + ".csv")).open(newline="") as fp:
        return list(csv.DictReader(fp))


def effects(rows, metric):
    # Rows are paired decision histories. Count an entry only if both
    # position and (for the speed metric) velocity match at first arrival.
    aa, ab, ba, bb = [
        sum(int(r[label + "_" + metric]) for r in rows)
        for label in ("a_old", "a_new", "b_old", "b_new")
    ]
    target = (ab - aa + bb - ba) / 2
    path = (ba - aa + bb - ab) / 2
    assert target + path == bb - aa
    return dict(aa=aa, ab=ab, ba=ba, bb=bb, target=target, path=path, delta=bb - aa)


def matched(folder):
    pairs = read(folder, "pairs")
    cuts = {
        (r["scene"], r["seed"], r["task"], r["reference"], r["comparison"])
        for r in pairs
        if int(r["cut"])
    }
    logs = read(folder, "matched")
    for scope, seeds in (("primary", SEEDS), ("replication", STRESS)):
        for a, b in MATCH:
            if b == "gate":
                continue
            rows = [
                r
                for r in logs
                if int(r["seed"]) in seeds
                and r["reference"] == a
                and r["comparison"] == b
                and (r["scene"], r["seed"], r["task"], a, b) not in cuts
            ]
            for metric in ("pos", "speed"):
                yield dict(
                    scope=scope,
                    reference=a,
                    comparison=b,
                    metric=metric,
                    decisions=len(rows),
                    multi=sum(int(x["siblings"]) > 1 for x in rows),
                    changes=sum(int(x["change"]) for x in rows),
                    new_set=sum(int(x["picks"]) for x in rows),
                    **effects(rows, metric),
                )


def sensitivity(folder, recheck):
    main = read(folder, "episodes")
    affected = {
        (r["scene"], r["seed"], r["task"]) for r in main if r["outcome"] in ("cpu", "calls")
    }

    def key(r):
        return r["scene"], r["seed"], r["task"], r["arm"]

    retry = {key(r): r for r in read(recheck, "episodes")} if affected else {}
    assert set(retry) == {(*k, a) for k in affected for a in ARMS}
    for scope, seeds in (("primary", SEEDS), ("replication", STRESS)):
        for a in ARMS:
            rows = [r for r in main if int(r["seed"]) in seeds and r["arm"] == a]
            common = [r for r in rows if key(r)[:3] not in affected]
            rerun = Counter(retry.get(key(r), r)["outcome"] for r in rows)
            yield dict(
                scope=scope,
                arm=a,
                n=len(rows),
                first=sum(r["outcome"] == "success" for r in rows),
                common=len(common),
                common_success=sum(r["outcome"] == "success" for r in common),
                replaced=len(rows) - len(common),
                substituted_success=rerun["success"],
                substituted_cuts=rerun["cpu"] + rerun["calls"],
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    write(args.folder / "effects.csv", list(matched(args.folder)))
    write(
        args.folder / "sensitivity.csv", list(sensitivity(args.folder, args.folder / "recheck"))
    )
