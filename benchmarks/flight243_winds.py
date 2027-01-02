"""Recheck every uncut success swap with 16 unobserved, common wind sequences."""

import argparse
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

from benchmarks import flight242_winds as previous
from benchmarks.flight234_summary import write
from benchmarks.flight240 import main
from benchmarks.flight241_effects import read
from benchmarks.flight243 import flight
from benchmarks.flight243_summary import audit_episode

ARMS = ("R242", "R243")
variants = partial(previous.variants, arms=ARMS, offset=243000000)
run = partial(previous.run, arms=ARMS, design=variants, rollout=flight)


def audit(folder, out, dest):
    previous.audit(folder, out, dest, arms=ARMS, design=variants, checker=audit_episode)
    by_start = defaultdict(Counter)
    for r in read(dest, "outcomes"):
        key = r["scene"], r["seed"], r["task"], r["step"]
        a, b = [r[arm + "_outcome"] for arm in ARMS]
        by_start[key].update(
            draws=1,
            cuts=int(a in ("cpu", "calls") or b in ("cpu", "calls")),
            before_wins=int(a == "success"),
            after_wins=int(b == "success"),
            gain=int(a != "success" and b == "success"),
            loss=int(a == "success" and b != "success"),
            before_posts=int(a == "post"),
            after_posts=int(b == "post"),
            before_limits=int(a == "limit"),
            after_limits=int(b == "limit"),
        )
    rows = []
    for r in read(folder, "divergences"):
        if (r["reference"], r["comparison"]) != ARMS or not int(r["gain"]):
            continue
        key = r["scene"], r["seed"], r["task"], r["action_step"]
        counts = by_start.pop(key)
        assert counts["draws"] == previous.DRAWS
        rows.append(
            dict(
                scene=key[0],
                seed=key[1],
                task=key[2],
                step=key[3],
                before=r["before"],
                after=r["after"],
                local=r["local"],
                accepted=r["accepted"],
                changed_ranking=r["changed_ranking"],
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
