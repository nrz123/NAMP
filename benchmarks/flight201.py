"""Rebuild or check R201 from measured trajectories, paths and warm-start logs."""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from benchmarks.flight197 import table
from benchmarks.flight201_cases import verify_all
from benchmarks.flight201_feedback import feedback
from benchmarks.flight201_same import matched
from experiments.flight197 import DISTANCES
from experiments.flight201 import ROOT, TEST
from experiments.flight201_run import ALL, POST, PRE


def summary(rows):
    n = len(rows)

    def total(k):
        return sum(r[k] for r in rows)

    d, p = total("decisions"), total("passes")
    return dict(
        n=n,
        success=sum(r["event"] == 1 for r in rows),
        fail=sum(r["event"] == -1 for r in rows),
        timeout=sum(r["event"] == 0 for r in rows),
        decisions=d,
        passes=p,
        success_pct=100 * sum(r["event"] == 1 for r in rows) / n,
        expansions=total("expansions") / p,
        stop_pct=total("stops") * 100 / p,
        nodes=total("nodes") / p,
        fine_nodes=total("fine_nodes") / p,
        sources=total("sources") / d,
        calls=total("calls") / d,
        cpu_ms=total("cpu") * 1000 / d,
        task_calls=total("calls") / n,
        task_ms=total("cpu") * 1000 / n,
        max_calls=max(r["max_calls"] for r in rows),
        max_ms=max(r["max_cpu"] for r in rows) * 1000,
        **{
            k: total(k)
            for k in (
                "depth0",
                "depth1",
                "depth2",
                "depth3",
                "stops",
                "stop_root",
                "fine_stops",
                "without_coarse",
                "resume",
                "fine_hit",
                "single_fine",
                "multi_fine",
                "additional",
                "positive_points",
                "repeated",
                "fine",
                "coarse",
                "extra",
                "strict",
                "start_extra",
                "start_strict",
                "start_action_changed",
                "start_best_changed",
                "first_longer",
                "last_longer",
            )
        },
        **{
            k: total(k) / n
            for k in (
                "first_depth",
                "first_fine",
                "first_top",
                "first_still",
                "first_wind",
                "last_depth",
                "last_fine",
                "last_top",
                "last_still",
                "last_wind",
                "best_wind",
            )
        },
    )


def report(rows):
    for arm in ALL:
        seq = [r for r in rows if r["arm"] == arm]
        assert len(seq) == len(TEST) * len(DISTANCES)
        for label in (
            "all",
            *DISTANCES,
            "a",
            "b",
            "initial_hit",
            "initial_miss",
            "fine_reached",
            "fine_missed",
        ):

            def select(r):
                return label in (
                    "all",
                    r["distance"],
                    r["group"],
                    "initial_hit" if r["start"] else "initial_miss",
                    "fine_reached" if r["start_fine_only"] else "fine_missed",
                )

            yield dict(arm=arm, subset=label, **summary(list(filter(select, seq))))


def effects(rows):
    # Draw entire seed blocks within the two checkpoint streams. Use a ratio
    # of totals for per-decision measures, retaining paired flight lengths.
    rng = np.random.default_rng(201)
    n = len(TEST)
    weights = np.empty((10000, n), dtype=int)
    for indices in (np.arange(0, n, 2), np.arange(1, n, 2)):
        weights[:, indices] = rng.multinomial(
            len(indices), np.full(len(indices), 1 / len(indices)), size=len(weights)
        )
    weights = weights.astype(float)
    cols = (
        "success",
        "calls",
        "cpu",
        "decisions",
        "expansions",
        "passes",
        "first_wind",
        "best_wind",
    )
    arr = {}
    for arm in ALL:
        group = [r for r in rows if r["arm"] == arm]
        assert [(r["seed"], r["distance"]) for r in group] == [
            (c, d) for c in TEST for d in DISTANCES
        ]
        arr[arm] = np.array(
            [[int(r["event"] == 1) if k == "success" else r[k] for k in cols] for r in group],
            float,
        ).reshape(n, 3, -1)
    contrasts = [(a, "fixed") for a in PRE[1:]] + [(a, POST[0]) for a in POST[1:]]
    contrasts += [(a, a.removeprefix("trained_")) for a in POST]
    contrasts += [(a, "fine") for a in ALL if a not in ("fixed", "fine")]
    for left, right in contrasts:
        for index, label in enumerate((*DISTANCES, "all")):
            a, b = (
                arr[k] if label == "all" else arr[k][:, index : index + 1, :]
                for k in (left, right)
            )
            x = (a - b)[:, :, 0]
            m = x.size
            wins, losses = int((x > 0).sum()), int((x < 0).sum())

            def stats(z):
                count = np.vstack([z.sum(axis=(0, 1)), weights @ z.sum(axis=1)]).T
                succ, calls, cpu, d, exp, p, first, best = count
                return dict(
                    success_pp=succ * 100 / m,
                    calls=calls / d,
                    cpu_ms=cpu * 1000 / d,
                    task_calls=calls / m,
                    task_ms=cpu * 1000 / m,
                    expansions=exp / p,
                    first_wind=first / m,
                    best_wind=best / m,
                )

            u, v = stats(a), stats(b)
            result = {}
            for key in u:
                delta = u[key] - v[key]
                lo, hi = np.quantile(delta[1:], [0.025, 0.975])
                result.update({key: delta[0], key + "_lo": lo, key + "_hi": hi})
            pvalue = (
                ""
                if label == "all"
                else (binomtest(wins, wins + losses).pvalue if wins + losses else 1.0)
            )
            yield dict(
                left=left,
                right=right,
                subset=label,
                n=m,
                wins=wins,
                losses=losses,
                tied=m - wins - losses,
                exact_p=pvalue,
                **result,
            )


def budgets(rows, training):
    for source, seq, alias in (
        ("train", training, "mode"),
        ("test", rows, "arm"),
        ("first_audit", rows, "arm"),
    ):
        for arm in dict.fromkeys(r[alias] for r in seq):
            data = [r for r in seq if r[alias] == arm]
            audit = source == "first_audit"
            key = "audit_" if audit else ""
            mx = "audit_" if audit else "max_"
            yield dict(
                source=source,
                arm=arm,
                flights=len(data),
                decisions=len(data) if audit else sum(r["decisions"] for r in data),
                calls=sum(r[key + "calls"] for r in data),
                cpu_s=sum(r[key + "cpu"] for r in data),
                max_calls=max(r[mx + "calls"] for r in data),
                max_cpu_s=max(r[mx + "cpu"] for r in data),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage", type=Path, help="Pack fresh results and rebuild tables")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--pack-only", action="store_true", help="Prepare closed loops for same-state probes"
    )
    args = parser.parse_args()
    if args.pack_only and not args.stage:
        parser.error("--pack-only requires --stage")
    rows = verify_all(args.root, args.stage, args.workers)
    if args.pack_only:
        print("R201 packed", len(rows), "flights")
        return
    tables = feedback(args.root)
    tables.update(matched(args.root, args.workers))
    for i, d in enumerate(DISTANCES):
        tables[f"flights_{i}"] = [r for r in rows if r["distance"] == d]
    tables.update(
        summary=list(report(rows)),
        paired=list(effects(rows)),
        budgets=list(budgets(rows, tables["episodes_train"])),
    )
    for name, data in tables.items():
        table(args.root / (name + ".csv"), data, bool(args.stage))
    print(
        "R201 verified",
        len(rows),
        "flights,",
        sum(r["passes"] for r in rows),
        "passes,",
        len(tables["episodes_train"]),
        "training episodes,",
        len(tables["pairs_train"]),
        "pairs.",
    )


if __name__ == "__main__":
    main()
