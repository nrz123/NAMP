"""Resample every actual R243/R244 action divergence without selecting on outcomes."""

import argparse
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

from benchmarks import flight242_winds as previous
from benchmarks.flight234_summary import write
from benchmarks.flight238 import courses
from benchmarks.flight240 import main
from benchmarks.flight241_effects import read
from benchmarks.flight241_winds import shifted
from benchmarks.flight244 import flight
from benchmarks.flight244_summary import audit_episode

ARMS = ("R243", "R244")
DRAWS = 4


def variants(folder):
    scenes = dict(courses())
    for r in read(folder, "pairs"):
        if (
            (r["reference"], r["comparison"]) != ARMS
            or int(r["cut"])
            or not int(r["action_step"])
        ):
            continue
        scene, seed, task, step = r["scene"], int(r["seed"]), r["task"], int(r["action_step"])
        for draw in range(DRAWS):
            noise = (
                244000000
                + seed * 128
                + 8 * list(scenes).index(scene)
                + 4 * int(task == "still")
                + draw
            )
            yield scene, seed, task, step, draw, noise, shifted(scenes[scene], step, noise)


run = partial(previous.run, arms=ARMS, design=variants, rollout=flight)


def audit(folder, out, dest):
    previous.audit(folder, out, dest, arms=ARMS, design=variants, checker=audit_episode)
    by_start = defaultdict(Counter)
    for r in read(dest, "outcomes"):
        key = r["scene"], r["seed"], r["task"], r["step"]
        a, b = [r[k + "_outcome"] for k in ARMS]
        cut = a in ("cpu", "calls") or b in ("cpu", "calls")
        by_start[key].update(
            draws=1,
            cuts=int(cut),
            before_wins=int(a == "success"),
            after_wins=int(b == "success"),
            gain=int(a != "success" and b == "success"),
            loss=int(a == "success" and b != "success"),
            gain_clean=int(not cut and a != "success" and b == "success"),
            loss_clean=int(not cut and a == "success" and b != "success"),
            before_posts=int(a == "post"),
            after_posts=int(b == "post"),
            before_limits=int(a == "limit"),
            after_limits=int(b == "limit"),
        )
    rows = []
    for r in read(folder, "divergences"):
        if (r["reference"], r["comparison"]) != ARMS:
            continue
        key = r["scene"], r["seed"], r["task"], r["action_step"]
        counts = by_start.pop(key)
        assert counts["draws"] == DRAWS
        rows.append(
            dict(
                scene=key[0],
                seed=key[1],
                task=key[2],
                step=key[3],
                before=r["before"],
                after=r["after"],
                duel=r["duel"],
                adjusted=r["adjusted"],
                veto=r["veto"],
                local_change=r["local_change"],
                **counts,
            )
        )
    assert not by_start
    write(dest / "by_start.csv", rows)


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
