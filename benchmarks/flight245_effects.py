"""Audit decision rankings and cluster uncertainty of paired continuation differences."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight241_effects import read
from benchmarks.flight244_local import DRAWS
from benchmarks.flight245 import SEEDS, STRESS


def ranking(folder):
    groups = defaultdict(list)
    for r in read(folder, "local"):
        if r["arm"] == "R245":
            groups[r["scope"], r["seed"], r["scene"], r["task"], r["step"]].append(r)
    for scope in ("primary", "replication", "all"):
        for field in ("nominal", "prior", "probability", "value", "used"):
            outcomes = []
            for key, part in sorted(groups.items()):
                if len(part) != 2 or (key[0] != scope and scope != "all"):
                    continue
                if field == "used" and not any(int(r["used"]) for r in part):
                    continue
                a, b = sorted(part, key=lambda r: float(r[field]), reverse=True)
                outcomes.append((int(a["new_wins"]), int(b["new_wins"])))
            if outcomes:
                d = np.array([a - b for a, b in outcomes])
                yield dict(
                    scope=scope,
                    rating=field,
                    n=len(d),
                    better=int(sum(d > 0)),
                    tied=int(sum(d == 0)),
                    worse=int(sum(d < 0)),
                    net=int(d.sum()),
                    pp=round(100 * float(d.mean()) / DRAWS, 4),
                )


def interval(weights, counts):
    k, n = counts.sum(axis=0)
    draws = weights @ counts
    x = draws[draws[:, 1] > 0]
    lo, hi = np.quantile(x[:, 0] / x[:, 1], (0.025, 0.975))
    return dict(n=int(n), delta=k / n, low=lo, high=hi)


def effects(folder):
    candidates = read(folder, "local")
    tests = read(folder, "backups")
    for scope, seeds in (("primary", SEEDS), ("replication", STRESS)):
        weights = np.random.default_rng(245).multinomial(
            len(seeds), np.full(len(seeds), 1 / len(seeds)), 20000
        )
        for group in ("all", "chosen"):
            for flag in (1, 0):
                counts = np.zeros((len(seeds), 2))
                for r in tests:
                    if (
                        r["scope"] != scope
                        or int(r["predicted"]) != flag
                        or (group == "chosen" and not int(r["used"]))
                    ):
                        continue
                    i = int(r["seed"]) - seeds.start
                    counts[i] += (
                        100 * (int(r["switched"]) - int(r["original"])),
                        int(r["draws"]),
                    )
                yield dict(
                    scope=scope,
                    comparison="switch_minus_hold_pp",
                    group=group,
                    available=flag,
                    **interval(weights, counts),
                )
        for before in ("prior", "raw"):
            counts = np.zeros((len(seeds), 2))
            for r in candidates:
                if r["arm"] != "R245" or r["scope"] != scope or r["raw"] == "":
                    continue
                i = int(r["seed"]) - seeds.start
                q = int(r["new_wins"]) / DRAWS
                a, b = float(r[before]), float(r["probability"])
                counts[i] += ((b - a) * (b + a - 2 * q), 1)
            yield dict(
                scope=scope,
                comparison="brier_minus_" + before,
                group="reviewed",
                available="",
                **interval(weights, counts),
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    folder = ap.parse_args().folder
    write(folder / "ranking.csv", list(ranking(folder)))
    write(folder / "paired_effects.csv", list(effects(folder)))
