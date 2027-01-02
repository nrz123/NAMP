"""Supplementary one-pass shooting with the same controller, pairing and wind law."""

import argparse
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from benchmarks import flight240 as runner
from benchmarks.flight251_cem import rollout
from benchmarks.flight252 import cases

SHOTS = ("S8", "S12")
shoot = partial(rollout, rounds=1)


def design(shard):
    for name, cls, s, t, _ in cases(shard):
        yield name, cls, s, t, SHOTS if (s // 2 + int(t == "still")) % 2 else SHOTS[::-1]


def run(job):
    folder, shard = job
    runner.run(None, folder, shard, design=design, rollout=shoot)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with get_context("fork").Pool(3) as pool:
        pool.map(run, [(args.folder, i) for i in range(8)])
