"""Rotate six controllers on one CPU, on two predetermined seeds per stratum."""

import argparse
import csv
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight249_serial import check, rerun
from benchmarks.flight252 import ARMS, SCOPES, cases, flight
from benchmarks.flight252_shoot import SHOTS, shoot

GROUP = (*ARMS, *SHOTS)


def subset(parity):
    seeds = {s for _, ids in SCOPES for s in ids[:2]}
    i = parity * 3
    for shard in range(parity, 8, 2):
        for name, cls, s, t, _ in cases(shard):
            if s in seeds:
                j = i % len(GROUP)
                order = GROUP[j:] + GROUP[:j]
                yield name, cls, s, t, order if (i // 6) % 2 else order[::-1]
                i += 1


def dispatch(base, name, cls, s, t, arm):
    fn = shoot if arm in SHOTS else flight
    yield from fn(base, name, cls, s, t, arm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("supplement", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path)
    args = ap.parse_args()
    if args.root:
        rerun(args.root, args.folder, design=subset, rollout=dispatch)
    rows = check(
        args.source,
        args.folder,
        design=subset,
        arms=GROUP,
        expected=48,
        extra_source=args.supplement,
    )
    path = args.folder / "comparison.csv"
    if args.root:
        write(path, rows)
    else:
        with path.open(newline="") as fp:
            assert list(csv.DictReader(fp)) == [{k: str(v) for k, v in r.items()} for r in rows]
