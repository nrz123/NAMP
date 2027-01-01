"""Fresh paired Flight203 runs. Use --seed for a single reproducible shard."""

import argparse
import csv
import gc
import sys
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight226 import measure
from benchmarks.flight229 import COUNTERS, Check
from experiments import flight229, flight230
from experiments.flight207_shadow import PrivateNodes
from experiments.hover181_warm import preload
from scenarios.flight203 import TASKS

SEEDS = range(230101, 230107)
ARMS = ("R229-light", "R230")
ENTRY = (
    "entry_draws",
    "known_exits",
    "entry_up",
    "entry_down",
    "stopped_chosen",
    "partial_controls",
    "partial_chosen",
    "review_reused",
)
REPORT = (
    "interface_draws",
    "interface_hits",
    "passage_only_votes",
    "span_stops",
    *COUNTERS,
    *ENTRY,
)


def flight(base, seed, task, arm):
    if arm == "R229-light":
        p = flight229.make(seed, task, Check, review_horizon=4, refinement_cap=32)
    else:
        assert arm == "R230"
        p = flight230.make(seed, task, Check)
    yield from evaluate(p, base, arm, REPORT)


def evaluate(p, base, arm, counters):
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.C.restore_weights(base.C.checkpoint_weights())
    p.branch = base.branch + 1
    p.successful_directions = [a.copy() for a in base.successful_directions]
    assert not p.limit_by_span
    env = p.boundary.env
    n = len(p.actions) + 1 + len(getattr(p, "partial_controls", ()))
    for _ in range(env.limit):
        previous = p.metrics.copy()
        row = measure(p, arm, distinct=True, max_draws=4)
        stats = p.metrics - previous
        row.update({k: stats[k] for k in counters})
        assert row["span_stops"] == 0 and row["interface_hits"] <= row["interface_draws"]
        if not row["cut"]:
            assert row["review_calls"] + row["review_reused"] <= (p.review_horizon - 1) * n
            assert row["known_exits"] <= row["entry_draws"]
            assert row["refinement_calls"] <= p.refinement_cap
            assert not row["fine_overlap_root"]
            if arm == "R230":
                assert not row["coarse_overlap_root"]
        yield row
        if row["cut"] or row["event"]:
            break


def main(root, seed=None, previous=None):
    compare(root, seed, previous, flight, SEEDS, ARMS, 229101)


def compare(root, seed, previous, rollout, seeds, arms, prior_start):
    preload()
    writer = None
    for parity in (0, 1):
        if previous is not None:
            wanted = (
                range(prior_start + parity, prior_start + 6, 2)
                if previous == "ab"[parity]
                else ()
            )
        else:
            wanted = [
                s
                for s in seeds
                if (seed is None or s == seed) and (s - seeds.start) % 2 == parity
            ]
        if not wanted:
            continue
        base = restore(root, 226101 + parity)
        gc.collect()
        for s in wanted:
            for i, task in enumerate(TASKS):
                order = arms if (s + i) % 2 == 0 else arms[::-1]
                for arm in order if previous is None else (arms[-1],):
                    for row in rollout(base, s, task, arm):
                        if writer is None:
                            columns = list(row)
                            for key in (
                                "first05",
                                "fine05",
                                "coarse05",
                                "fine_raw",
                                "coarse_raw",
                                "fine_goal",
                                "coarse_goal",
                                "span05",
                                "iterations",
                                "coarse_graphs",
                                "action",
                                "event",
                                "height",
                                "distance",
                            ):
                                if key not in columns:
                                    columns.append(key)
                            writer = csv.DictWriter(
                                sys.stdout, fieldnames=columns, lineterminator="\n"
                            )
                            writer.writeheader()
                        writer.writerow(row)
                    sys.stdout.flush()
        del base
        gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int, choices=SEEDS)
    group.add_argument("--previous", choices=("a", "b"), help="R230 on the archived R229 cases")
    main(**vars(ap.parse_args()))
