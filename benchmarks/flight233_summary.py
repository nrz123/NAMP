"""Verify route ownership, budget accounting, complete pairs and control outcomes."""

import csv
import sys
from pathlib import Path

from benchmarks.flight230_summary import TOTALS, summarize

ARMS = ("R230", "R233")
SEEDS = range(234101, 234107)
ROUTE = (
    "fine_guides",
    "routes_saved",
    "suffix_offered",
    "suffix_valid",
    "suffix_kept",
    "chain_kept",
    "guide_selected",
    "ranked_selected",
    "local_graphs",
    "bounded_faces",
    "tail_cuts",
)


def checked(rows):
    saved = {}
    for r in sorted(rows, key=lambda x: (x["seed"], x["task"], x["arm"], int(x["step"]))):
        key = r["seed"], r["task"], r["arm"]
        stats = {k: int(r[k]) for k in ROUTE}
        assert min(stats.values()) >= 0
        if r["arm"] == "R230":
            assert not any(stats.values())
        else:
            assert (
                stats["suffix_kept"]
                <= stats["suffix_valid"]
                <= stats["suffix_offered"]
                <= saved.get(key, 0)
            )
            assert stats["local_graphs"] == 0 or stats["suffix_valid"]
            assert stats["routes_saved"] <= int(r["witness_decisions"]) <= 1
            if not r["cut"]:
                assert stats["local_graphs"] <= int(r["coarse_graphs"])
                assert not stats["routes_saved"] or r["event"] == "0"
                assert (
                    sum(
                        stats[k]
                        for k in (
                            "chain_kept",
                            "guide_selected",
                            "ranked_selected",
                            "suffix_kept",
                        )
                    )
                    <= 1
                )
            saved[key] = stats["routes_saved"]
        yield r


def episodes(path, previous=False):
    with Path(path).open(newline="") as f:
        yield from summarize(
            checked(csv.DictReader(f)),
            previous,
            seeds=range(233101, 233107) if previous else SEEDS,
            arms=("R233",) if previous else ARMS,
            totals=TOTALS + ROUTE,
        )


if __name__ == "__main__":
    results = list(episodes(sys.argv[1]))
    if len(sys.argv) > 2:
        results.extend(episodes(sys.argv[2], True))
    out = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(results)
