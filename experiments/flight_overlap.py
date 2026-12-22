"""Closed-loop smoke check on the two frozen R208 streams. No training or writes."""

import csv
import sys

from experiments.flight201_run import observed
from experiments.flight208_run import CONFIRM, ROOT, planner
from experiments.hover181 import stream
from scenarios.flight203 import TASKS


def run(seed, task, *, legacy_regions=False):
    p, digest = planner(ROOT, seed, task, "full", legacy_regions=legacy_regions)
    e = p.boundary.env
    fine_hits = coarse_hits = coarse_only = root_hits = calls = 0
    cpu = 0.0
    while not e.event(e.s) and e.steps < e.limit:
        d, log = observed(p)
        passes = log["contacts"]
        fine = any(levels[0][0] > 0 for levels in passes)
        coarse = any(z[0] > 0 for levels in passes for z in levels[1:])
        fine_hits += fine
        coarse_hits += coarse
        coarse_only += coarse and not fine
        root_hits += any(levels[0][1] for levels in passes)
        cpu += log["cpu"]
        calls += log["calls"]
        p.execute(d)
    return dict(
        seed=seed,
        stream=stream(seed),
        task=task,
        rule="legacy" if legacy_regions else "overlap",
        steps=e.steps,
        event=e.event(e.s),
        fine_hits=fine_hits,
        coarse_hits=coarse_hits,
        coarse_only=coarse_only,
        fine_root_hits=root_hits,
        calls=calls,
        cpu=cpu,
        checkpoint=digest,
    )


def main():
    writer = None
    for seed in CONFIRM[:2]:
        for task in TASKS:
            for legacy in (True, False):
                row = run(seed, task, legacy_regions=legacy)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                sys.stdout.flush()


if __name__ == "__main__":
    main()
