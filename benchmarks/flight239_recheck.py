"""Repeat every CPU or call cut in all arms. Leave the primary table untouched."""

import argparse
import gc
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight234_summary import write
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight239 import ARMS, COLUMNS, flight
from benchmarks.flight239_summary import episode
from experiments.hover181_warm import preload


def rerun(root, folder):
    preload()
    traces = trials((folder / "traces").glob("*.csv"), COLUMNS)
    keys = sorted({key[:3] for key, seq in traces.items() if seq[-1]["cut"]})
    if not keys:
        return
    lines = []
    for parity in range(2):
        chunk = [k for k in keys if (k[1] - 1) % 2 == parity]
        if not chunk:
            continue
        base = restore(root, 226101 + parity)
        gc.collect()
        for key in chunk:
            scene, seed, task = key
            cls = dict(courses())[scene]
            for arm in reversed(ARMS):
                seq = [
                    {k: str(r[k]) if r.get(k) is not None else "" for k in COLUMNS}
                    for r in flight(base, scene, cls, seed, task, arm)
                ]
                lines.extend(seq)
        del base
        gc.collect()
    write(folder / "recheck_steps.csv", lines)
    review(folder, folder)


def review(folder, output):
    primary = trials((folder / "traces").glob("*.csv"), COLUMNS)
    keys = sorted({key[:3] for key, seq in primary.items() if seq[-1]["cut"]})
    if not keys:
        return
    groups = trials([folder / "recheck_steps.csv"], COLUMNS)
    assert set(groups) == {(*k, a) for k in keys for a in ARMS}
    designs = dict(courses())
    results = []
    for parity in range(2):
        for key in keys:
            if (key[1] - 1) % 2 != parity:
                continue
            for arm in reversed(ARMS):
                seq = groups[(*key, arm)]
                results.append(episode(key, designs[key[0]], arm, seq))
                old = primary[(*key, arm)]
                if not old[-1]["cut"] and not seq[-1]["cut"]:
                    for a, b in zip(old, seq, strict=True):
                        assert all(a[k] == b[k] for k in COLUMNS if k != "cpu")
    write(output / "recheck.csv", results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, nargs="?")
    ap.add_argument("--review", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    if args.review:
        review(args.folder, args.review)
    elif args.root:
        rerun(args.root, args.folder)
    else:
        ap.error("provide a checkpoint root or a replay output directory")
