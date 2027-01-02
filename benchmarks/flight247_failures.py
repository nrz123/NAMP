"""Reconstruct where route support disappeared before physical failures."""

import argparse
import csv
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import read
from benchmarks.flight247 import COLUMNS, SEEDS, STRESS


def outcomes(folder):
    with (folder / "episodes.csv").open(newline="") as fp:
        return {
            (r["scene"], int(r["seed"]), r["task"], r["arm"]): r["outcome"]
            for r in csv.DictReader(fp)
        }


def describe(rows):
    # A short prefix forecast is not a witnessed route to the goal.
    done = [r for r in rows if not r["cut"]]
    n = len(done)
    hits = [int(r["screen_hits"]) or int(r["witness_decisions"]) for r in done]
    # First alert after two successive decisions with no recorded hit.
    # A retrospective lead of zero includes the terminal decision.
    lost = next((i + 1 for i in range(1, n) if not hits[i - 1] and not hits[i]), 0)
    last = max((i for i, h in enumerate(hits, 1) if h), default=0)
    full = [int(r["step"]) for r in done if int(r["full"])]
    guard = [int(r["step"]) for r in done if "guard" in read(r)]
    prefix = [int(r["step"]) for r in done if int(r["prefix"])]
    return dict(
        executed=n,
        verified_steps=sum(hits),
        last_verified=last,
        unsupported_tail=n - last,
        first_two_misses=lost,
        subsequent_steps=n - lost if lost else "",
        full=len(full),
        first_full=min(full, default=0),
        guard=len(guard),
        last_guard=max(guard, default=0),
        prefix=len(prefix),
        last_prefix=max(prefix, default=0),
        final_approach=int(done[-1]["approach_choice"]) if n else "",
        final_incomplete=int(done[-1]["incomplete_choice"]) if n else "",
        coarse_goal=sum(int(r["coarse_goal"]) for r in done),
        fine_goal=sum(int(r["fine_goal"]) for r in done),
        minimum_height=min((float(r["height"]) for r in done), default=""),
        maximum_height=max((float(r["height"]) for r in done), default=""),
    )


def collect(main, budget, fresh):
    for folder, reference in ((main, budget), (fresh, fresh)):
        out = outcomes(folder)
        cem = outcomes(reference)
        data = trials((folder / "traces").glob("*.csv"), COLUMNS)
        for k in sorted(out):
            if k[-1] != "R247":
                continue
            scene, seed, task = k[:3]
            batch = (
                "confirmation"
                if folder == fresh
                else (
                    "primary" if seed in SEEDS else "stress" if seed in STRESS else "transfer"
                )
            )
            yield dict(
                scope=batch,
                scene=scene,
                seed=seed,
                task=task,
                R246=out[(*k[:3], "R246")],
                R247=out[k],
                CEM8=cem[(*k[:3], "CEM8")],
                **describe(data[k]),
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    folder = ap.parse_args().folder
    rows = list(collect(folder, folder / "budget", folder / "confirmation"))
    assert len(rows) == 704
    write(folder / "route_support.csv", rows)
