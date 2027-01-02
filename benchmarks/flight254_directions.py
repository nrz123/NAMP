"""Measure the quality of two physically evaluated alternatives at matched states."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight240_summary import read as audit
from benchmarks.flight247_summary import sign_test
from benchmarks.flight250_effects import read
from benchmarks.flight254 import SCOPES


def evidence(folder, out):
    observed = {}
    for path in sorted((folder / "traces").glob("R254_*.csv")):
        with path.open(newline="") as fp:
            for r in csv.DictReader(fp):
                if r["full"] != "1" or r["cut"]:
                    continue
                a = audit(r).get("advance")
                if not a or a["guided"] == a["default"]:
                    continue
                key = r["scene"], int(r["seed"]), r["task"]
                assert key not in observed and len(a["values"]) == 2
                lo, hi = sorted(a["values"], key=lambda x: x[1])
                assert (a["guided"] > 0) == (hi[2] > lo[2])
                observed[key] = abs(hi[2] - lo[2])
    rows = []
    for r in read(out, "first"):
        if not int(r["changed_sign"]):
            continue
        key = r["scene"], int(r["seed"]), r["task"]
        d = observed.pop(key)
        rows.append(
            dict(
                scene=key[0],
                seed=key[1],
                task=key[2],
                gap=d,
                switch=int(r["Geom_changed"]),
                gain=int(r["Geom_gain"]),
                **{
                    name: int(r[name])
                    for name in (
                        "extra_hit",
                        "eligible",
                        "used",
                        "Geom_extra_hit",
                        "Geom_eligible",
                        "Geom_used",
                    )
                },
            )
        )
    assert not observed
    return rows


def metrics(rows):
    # Confidence bands are descriptive. No threshold is fitted or used by the rollout.
    for name, group in (
        ("all", rows),
        ("under_0.05", [r for r in rows if r["gap"] < 0.05]),
        ("0.05_to_0.15", [r for r in rows if 0.05 <= r["gap"] < 0.15]),
        ("at_least_0.15", [r for r in rows if r["gap"] >= 0.15]),
    ):
        if not group:
            continue
        counts = Counter(r["seed"] for r in group)
        rng = np.random.default_rng(254)
        for k in ("extra_hit", "eligible", "used", "success"):
            changes = [
                dict(
                    seed=r["seed"], gain=r["gain"] if k == "success" else r[k] - r["Geom_" + k]
                )
                for r in group
            ]
            totals = Counter()
            for item in changes:
                totals[item["seed"]] += item["gain"]
            num = np.zeros(20000)
            den = np.zeros(20000)
            for _, ids in SCOPES:
                seeds = [s for s in ids if counts[s]]
                if seeds:
                    w = rng.multinomial(len(seeds), [1 / len(seeds)] * len(seeds), len(num))
                    num += w @ np.array([totals[s] for s in seeds])
                    den += w @ np.array([counts[s] for s in seeds])
            lo, hi = np.quantile(100 * num / den, [0.025, 0.975])
            yield dict(
                group=name,
                metric=k,
                n=len(group),
                seeds=len(counts),
                increased=sum(r["gain"] > 0 for r in changes),
                decreased=sum(r["gain"] < 0 for r in changes),
                diff_pp=100 * sum(totals.values()) / len(group),
                lo=lo,
                hi=hi,
                sign_p=sign_test(changes),
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    # Read the recomputed first controls even when the archives live elsewhere.
    records = evidence(args.folder, args.out)
    write(args.out / "directions.csv", records)
    write(args.out / "direction_effects.csv", list(metrics(records)))
