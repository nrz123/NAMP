"""Frozen out-of-layout test. Primary contrast R252 minus D24 across both wind regimes."""

import argparse
from functools import partial
from pathlib import Path

from benchmarks import flight240 as prior
from benchmarks.flight237 import TASKS
from benchmarks.flight252_serial import dispatch
from experiments.flight203 import Limited
from scenarios.flight237 import wall
from scenarios.flight249 import PersistentGust

ARMS = ("R251", "R252", "D24", "S12")
STRATA = (("low", range(298101, 298149)), ("high", range(299101, 299149)))
RHO = {"low": 0.35, "high": 0.85}
OPENING = (2.15, 0.22, 0.62)


def designs():
    for tag, _ in STRATA:
        for sign in (-1, 1):
            geometry = wall("shift", sign, opening=OPENING)
            yield (
                f"{tag}{sign:+d}",
                type("Shifted", (PersistentGust, geometry, Limited), {"rho": RHO[tag]}),
            )


def cases(shard):
    for i, (name, cls) in enumerate(designs()):
        for s in dict(STRATA)[name[:-2]][shard::8]:
            for j, t in enumerate(TASKS):
                k = ((s - 101) // 8 + i + j * 2 + shard) % 4
                order = ARMS[k:] + ARMS[:k]
                yield name, cls, s, t, order if s // 32 % 2 else order[::-1]


run = partial(prior.run, design=cases, rollout=dispatch)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--parity", type=int, choices=(0, 1), required=True)
    args = ap.parse_args()
    prior.main(args.root, args.folder, args.parity, None, runner=run)
