"""Paired resource contrasts by seed and sensitivity to actual CPU cuts."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import read as audit
from benchmarks.flight241_effects import read
from benchmarks.flight242 import ARMS, COLUMNS, SEEDS, STRESS
from benchmarks.flight242_summary import REFS


def cost_interval(x):
    # A row contains both arms' totals for all matched tasks of one seed.
    views = np.array(x, float)
    sums = views.sum(axis=0)
    if not sums[0]:
        return ("", "", "")
    weights = np.random.default_rng(242).multinomial(len(x), np.full(len(x), 1 / len(x)), 20000)
    tot = weights @ views
    good = tot[:, 0] > 0
    low, high = np.quantile(100 * (tot[good, 1] / tot[good, 0] - 1), [0.025, 0.975])
    return tuple(round(float(y), 4) for y in (100 * (sums[1] / sums[0] - 1), low, high))


def divergences(folder):
    data = trials((folder / "traces").glob("*.csv"), COLUMNS)
    for r in read(folder, "pairs"):
        if (
            (r["reference"], r["comparison"]) != ("reach", "R242")
            or int(r["cut"])
            or not int(r["action_step"])
        ):
            continue
        key = r["scene"], int(r["seed"]), r["task"]
        index = int(r["action_step"]) - 1
        left, right = (data[(*key, a)][index] for a in ("reach", "R242"))
        d = audit(right)
        added = d.get("additional", {})
        j = added.get("adopted", -1)
        yield dict(
            **r,
            prior_full=left["full"],
            new_full=right["full"],
            risk_trigger=int(d.get("preview", {}).get("alert", False)),
            new_route=added["routes"][j][0] if j >= 0 else "",
            base_rank=d.get("regional", {}).get("index", ""),
            wind_choice=d.get("wind", {}).get("choice", ""),
        )


def run(folder, *, arms=ARMS, refs=REFS, primary=SEEDS, stress=STRESS, differences=divergences):
    def load(f):
        return {
            (r["scene"], int(r["seed"]), r["task"], r["arm"]): r for r in read(f, "episodes")
        }

    main = load(folder)
    cut = ("cpu", "calls")
    affected = {k[:3] for k, r in main.items() if r["outcome"] in cut}
    retry = load(folder / "recheck") if affected else {}
    assert set(retry) == {(*k, a) for k in affected for a in arms}
    costs = []
    checks = []
    for scope, seeds in (("primary", primary), ("replication", stress)):
        keys = sorted({k[:3] for k in main if k[1] in seeds})
        for a, b in refs:
            complete = [
                k for k in keys if all(main[(*k, x)]["outcome"] not in cut for x in (a, b))
            ]
            for metric in ("cpu", "graph_ns", "calls", "face_calls", "full", "over150ms"):
                by_seed = [
                    [
                        sum(float(main[(*k, x)][metric]) for k in complete if k[1] == s)
                        for x in (a, b)
                    ]
                    for s in seeds
                ]
                pct, lo, hi = cost_interval(by_seed)
                before, after = np.sum(by_seed, axis=0)
                costs.append(
                    dict(
                        scope=scope,
                        reference=a,
                        comparison=b,
                        clean=len(complete),
                        metric=metric,
                        before=round(before, 6),
                        after=round(after, 6),
                        pct=pct,
                        lo=lo,
                        hi=hi,
                    )
                )
            for method in ("first", "both_finished", "all_finished", "substituted"):
                counts = Counter()
                for k in keys:
                    if (
                        method == "both_finished"
                        and k not in complete
                        or method == "all_finished"
                        and k in affected
                    ):
                        continue
                    data = retry if method == "substituted" and k in affected else main
                    old, new = [data[(*k, x)]["outcome"] for x in (a, b)]
                    counts.update(
                        n=1,
                        cuts=int(old in cut or new in cut),
                        old=int(old == "success"),
                        new=int(new == "success"),
                        rescued=int(old != "success" and new == "success"),
                        lost=int(old == "success" and new != "success"),
                        old_post=int(old == "post"),
                        new_post=int(new == "post"),
                    )
                checks.append(
                    dict(scope=scope, reference=a, comparison=b, method=method, **counts)
                )
    write(folder / "costs.csv", costs)
    write(folder / "sensitivity.csv", checks)
    rows = list(differences(folder))
    if rows:
        write(folder / "divergences.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    run(ap.parse_args().folder)
