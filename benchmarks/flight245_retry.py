"""One paired rerun of interrupted additional-wind checks, preserving original results."""

import argparse
from functools import partial
from pathlib import Path

from benchmarks import flight242_winds as previous
from benchmarks.flight240 import main
from benchmarks.flight241_effects import read
from benchmarks.flight245_summary import audit_episode
from benchmarks.flight245_winds import ARMS, run, variants


def interrupted(folder):
    pairs = {
        (r["scene"], int(r["seed"]), r["task"], int(r["draw"]))
        for r in read(folder / "extended", "outcomes")
        if any(r[a + "_outcome"] in ("cpu", "calls") for a in ARMS)
    }
    for case in variants(folder, extended=True):
        scene, seed, task, _, draw, _, _ = case
        if (scene, seed, task, draw) in pairs:
            yield case


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--review", type=Path)
    args = ap.parse_args()
    parities = sorted({(case[1] - 1) % 2 for case in interrupted(args.folder)})
    if args.review and parities:
        previous.audit(
            args.folder,
            args.out,
            args.review,
            arms=ARMS,
            design=interrupted,
            checker=audit_episode,
        )
    elif args.root:
        runner = partial(run, folder=args.folder, design=interrupted)
        for parity in parities:
            main(args.root, args.out, parity, None, runner=runner)
    elif not args.review:
        ap.error("pass --review or --root")
