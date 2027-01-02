"""Repeat the entire set of arms at every interrupted start, without overwriting it."""

import argparse
import csv
import gc
from multiprocessing import get_context
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight240 import ARMS, COLUMNS, flight
from benchmarks.flight240_summary import analyze
from experiments.hover181_warm import preload


def cases(primary):
    return sorted({key[:3] for key, seq in primary.items() if seq[-1]["cut"]})


def run(root, keys, output, parity, *, arms=ARMS, rollout=flight):
    keys = [key for key in keys if (key[1] - 1) % 2 == parity]
    if not keys:
        return
    preload()
    base = restore(root, 226101 + parity)
    gc.collect()
    gc.freeze()
    output.mkdir(parents=True, exist_ok=True)
    children = []
    for part in range(min(2, len(keys))):
        work = get_context("fork").Process(
            target=repeat, args=(base, keys[part::2], output, parity, part, arms, rollout)
        )
        work.start()
        children.append(work)
    for work in children:
        work.join()
    if any(w.exitcode for w in children):
        raise RuntimeError("recheck failed")


def repeat(base, keys, output, parity, part, arms=ARMS, rollout=flight):
    with (output / f"retry{parity}_{part}.csv").open("w", newline="") as fp:
        out = csv.DictWriter(fp, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
        out.writeheader()
        for scene, seed, task in keys:
            for arm in reversed(arms):
                for row in rollout(base, scene, dict(courses())[scene], seed, task, arm):
                    out.writerow(row)
                fp.flush()


def review(primary, output, dest, *, audit=analyze):
    keys = cases(primary)
    if not keys:
        return
    groups = trials(output.glob("retry*.csv"), COLUMNS)
    for k, seq in groups.items():
        old = primary[k]
        for x, y in zip(old, seq):
            if x["cut"] or y["cut"]:
                break
            assert all(x[col] == y[col] for col in COLUMNS if col != "cpu"), (k, x["step"])
    audit(groups, keys, dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("primary", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--parity", type=int, choices=(0, 1))
    ap.add_argument("--review", type=Path)
    args = ap.parse_args()
    primary = trials(args.primary.glob("*.csv"), COLUMNS)
    if args.review:
        review(primary, args.output, args.review)
    elif args.root and args.parity is not None:
        run(args.root, cases(primary), args.output, args.parity)
    else:
        ap.error("pass --review or both --root and --parity")
