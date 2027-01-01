"""Recheck the 42 R226 initial states with the two frozen R223 streams."""

import argparse
import csv
import gc
import sys
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight226 import Audit, measure
from experiments import flight227
from experiments.flight207_shadow import PrivateNodes
from experiments.hover181_warm import preload
from scenarios.flight203 import TASKS


def check(base, seed, task):
    p = flight227.make(seed, task, Audit)
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.C.restore_weights(base.C.checkpoint_weights())
    p.branch = base.branch + 1
    p.successful_directions = [a.copy() for a in base.successful_directions]
    assert not p.limit_by_span
    row = measure(p, "R227", distinct=True)
    for field in ("interface_draws", "interface_hits", "passage_only_votes", "span_stops"):
        row[field] = p.metrics[field]
    assert row["span_stops"] == 0
    assert row["passage_only_votes"] <= row["interface_hits"] <= row["interface_draws"]
    return row


def main(root, stream):
    preload()
    records = []
    for parity in [0, 1] if stream == "both" else [int(stream == "b")]:
        base = restore(root, 226101 + parity)
        gc.collect()
        for seed in range(226101 + parity, 226107, 2):
            for task in TASKS:
                records.append(check(base, seed, task))
        del base
        gc.collect()
    fields = dict.fromkeys(k for row in records for k in row)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(fields), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--stream", choices=("a", "b", "both"), default="both")
    args = ap.parse_args()
    main(args.root, args.stream)
