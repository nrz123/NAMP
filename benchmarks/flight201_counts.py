"""Read-only comparison of counting scopes. Never feed later passes into planning."""

import argparse
from collections import Counter
from pathlib import Path

from benchmarks.flight197 import table
from experiments.flight197 import DISTANCES
from experiments.flight201 import ROOT, TEST
from experiments.flight201_run import ALL
from experiments.hover180 import read


def scopes(r):
    hits = [{tuple(p) for p in row[0]} for row in r["hits"]]
    all_points = set().union(*hits)
    count = sum(map(bool, hits))
    return dict(
        decisions=1,
        passes=len(hits),
        one_pass_two=sum(len(x) >= 2 for x in hits),
        any_hit=int(count > 0),
        two_rounds=int(count >= 2),
        consecutive=int(any(x and y for x, y in zip(hits, hits[1:]))),
        adjacent_same=int(any(x & y for x, y in zip(hits, hits[1:]))),
        distinct_two=int(len(all_points) >= 2),
        distinct_three=int(len(all_points) >= 3),
        two_before_final=int(len(set().union(*hits[:-1])) >= 2),
        three_before_final=int(len(set().union(*hits[:-1])) >= 3),
    )


def counts(root):
    data = {(m, k): Counter() for m in ALL for k in ("all", *DISTANCES)}
    for seed in TEST:
        trials = read(root / f"{seed}.json.gz")
        for d, flight in zip(DISTANCES, trials, strict=True):
            for m in ALL:
                for r in flight[m]["log"]:
                    stats = scopes(r)
                    data[m, d].update(stats)
                    data[m, "all"].update(stats)
    return [dict(arm=m, subset=k, **row) for (m, k), row in data.items()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    table(args.root / "counting.csv", counts(args.root), args.write)
