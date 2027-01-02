"""Resample only the unseen wind at every joint vs reach control divergence."""

import argparse
import csv
from collections import defaultdict
from functools import partial
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight240 import main
from benchmarks.flight241 import COLUMNS, flight
from benchmarks.flight241_effects import read
from benchmarks.flight241_summary import replay

ARMS = ("joint", "reach")
DRAWS = 16


def shifted(cls, step, noise):
    class Shifted(cls):
        def step(self, action):
            if self.steps + 1 == step:
                self.resample_future(noise)
            return super().step(action)

    return Shifted


def settings(folder):
    for r in read(folder, "pairs"):
        if (r["reference"], r["comparison"]) != ARMS or int(r["cut"]):
            continue
        step = int(r["action_step"])
        if step:
            yield r["scene"], int(r["seed"]), r["task"], step


def variants(folder):
    scenes = dict(courses())
    for scene, seed, task, step in settings(folder):
        for draw in range(DRAWS):
            noise = 241000000 + seed * 32 + draw
            cls = shifted(scenes[scene], step, noise)
            yield scene, seed, task, step, draw, noise, cls


def run(base, out, shard, *, folder):
    with (out / f"wind{shard}.csv").open("w", newline="") as fp:
        log = csv.DictWriter(
            fp, fieldnames=["draw", *COLUMNS], extrasaction="ignore", lineterminator="\n"
        )
        log.writeheader()
        for scene, seed, task, step, draw, noise, cls in variants(folder):
            if (seed - 1) % 2 + 2 * (draw % 4) != shard:
                continue
            for arm in ARMS if (draw // 4) % 2 else ARMS[::-1]:
                for r in flight(base, scene, cls, seed, task, arm):
                    log.writerow(dict(r, draw=draw))
                fp.flush()


def audit(folder, out, dest):
    original = trials((folder / "traces").glob("*.csv"), COLUMNS)
    data = defaultdict(list)
    for path in out.glob("wind*.csv"):
        with path.open(newline="") as fp:
            for r in csv.DictReader(fp):
                data[r["scene"], int(r["seed"]), r["task"], int(r["draw"]), r["arm"]].append(r)
    scores = []
    for scene, seed, task, step, draw, noise, cls in variants(folder):
        key = scene, seed, task
        row = dict(scene=scene, seed=seed, task=task, step=step, draw=draw, noise=noise)
        for arm in ARMS:
            seq = data.pop((*key, draw, arm))
            before = original[(*key, arm)]
            for j, r in enumerate(seq[:step]):
                if r["cut"]:
                    break
                for field in ("action", "policy", "digest", "audit", "calls"):
                    assert r[field] == before[j][field], (key, step, j, field)
            result, _ = replay(key, cls, arm, seq, [])
            for k in ("outcome", "calls", "cpu"):
                row[arm + "_" + k] = result[k]
        scores.append(row)
    assert not data
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "outcomes.csv", scores)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--parity", type=int, choices=(0, 1))
    ap.add_argument("--review", type=Path)
    args = ap.parse_args()
    if args.review:
        audit(args.folder, args.out, args.review)
    elif args.root and args.parity is not None:
        main(args.root, args.out, args.parity, None, runner=partial(run, folder=args.folder))
    else:
        ap.error("pass --review or both --root and --parity")
