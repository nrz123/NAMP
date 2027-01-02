"""Offline R242 diagnostic on every uncut reach/R242 pair with a different success indicator."""

import argparse
import csv
from collections import defaultdict
from functools import partial
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight240 import main
from benchmarks.flight240_summary import read as read_log
from benchmarks.flight241_effects import read
from benchmarks.flight241_winds import shifted
from benchmarks.flight242 import COLUMNS, flight
from benchmarks.flight242_summary import audit_episode

ARMS = ("reach", "R242")
DRAWS = 16


def settings(folder, arms=ARMS):
    for r in read(folder, "pairs"):
        if (r["reference"], r["comparison"]) != arms or int(r["cut"]):
            continue
        step = int(r["action_step"])
        if step and int(r["gain"]):
            yield r["scene"], int(r["seed"]), r["task"], step


def variants(folder, arms=ARMS, offset=242000000):
    scenes = dict(courses())
    for scene, seed, task, step in settings(folder, arms):
        for draw in range(DRAWS):
            noise = (
                offset
                + seed * 128
                + (64 if scene.endswith("+1") else 0)
                + (32 if task == "still" else 0)
                + draw
            )
            cls = shifted(scenes[scene], step, noise)
            yield scene, seed, task, step, draw, noise, cls


def run(base, out, shard, *, folder, arms=ARMS, design=variants, rollout=flight):
    with (out / f"wind{shard}.csv").open("w", newline="") as fp:
        log = csv.DictWriter(
            fp, fieldnames=["draw", *COLUMNS], extrasaction="ignore", lineterminator="\n"
        )
        log.writeheader()
        for scene, seed, task, step, draw, noise, cls in design(folder):
            if (seed - 1) % 2 + 2 * (draw % 4) != shard:
                continue
            for arm in arms if (draw // 4) % 2 else arms[::-1]:
                for r in rollout(base, scene, cls, seed, task, arm):
                    log.writerow(dict(r, draw=draw))
                fp.flush()


def audit(folder, out, dest, *, arms=ARMS, design=variants, checker=audit_episode):
    original = trials((folder / "traces").glob("*.csv"), COLUMNS)
    data = defaultdict(list)
    for path in out.glob("wind*.csv"):
        with path.open(newline="") as fp:
            for r in csv.DictReader(fp):
                data[r["scene"], int(r["seed"]), r["task"], int(r["draw"]), r["arm"]].append(r)
    scores = []
    for scene, seed, task, step, draw, noise, cls in design(folder):
        key = scene, seed, task
        row = dict(scene=scene, seed=seed, task=task, step=step, draw=draw, noise=noise)
        for arm in arms:
            seq = data.pop((*key, draw, arm))
            before = original[(*key, arm)]
            for j, r in enumerate(seq[:step]):
                if r["cut"]:
                    break
                u, v = read_log(r), read_log(before[j])
                u.pop("engine", None)
                v.pop("engine", None)
                assert u == v
                for field in ("action", "policy", "digest", "calls"):
                    assert r[field] == before[j][field], (key, step, j, field)
            result = checker(key, cls, arm, seq, [])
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
