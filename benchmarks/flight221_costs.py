"""Recompute paired resource ratios with seed-cluster intervals from verified tables."""

import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks.flight221_verify import SEEDS, save


def main(root):
    def read(name):
        with (root / name).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    rng = np.random.default_rng(221)
    draws = np.column_stack([rng.choice(np.arange(k, 16, 2), (20000, 8)) for k in (0, 1)])
    rows = read("common_prefix.csv")
    flights = read("flights.csv")
    out = []
    for ref in ("coarse", "off"):
        sub = [r for r in rows if r["reference"] == ref]
        for sample in ("all", "aligned", "aligned_coarse"):
            for metric in ("calls", "cpu"):
                X = []
                for seed in SEEDS:
                    if sample == "all":
                        v = [r for r in flights if int(r["seed"]) == seed]
                        X.append(
                            [
                                sum(float(r[metric]) for r in v if r["arm"] == a)
                                for a in (ref, "split")
                            ]
                        )
                    else:
                        v = [
                            r
                            for r in sub
                            if int(r["seed"]) == seed
                            and (sample == "aligned" or int(r["coarse_step"]))
                        ]
                        assert all(
                            all(
                                int(r[k])
                                for k in (
                                    "same_action",
                                    "same_values",
                                    "same_nodes",
                                    "same_policy",
                                )
                            )
                            for r in v
                        )
                        X.append(
                            [
                                sum(float(r[metric + "_" + s]) for r in v)
                                for s in ("before", "after")
                            ]
                        )
                X = np.asarray(X)
                sim = X[draws].sum(axis=1)
                before, after = X.sum(axis=0)
                low, high = np.percentile(100 * (1 - sim[:, 1] / sim[:, 0]), [2.5, 97.5])
                out.append(
                    dict(
                        reference=ref,
                        sample=sample,
                        metric=metric,
                        before=before,
                        after=after,
                        saved_pct=100 * (1 - after / before),
                        low_pct=low,
                        high_pct=high,
                    )
                )
    save(root / "costs.csv", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
