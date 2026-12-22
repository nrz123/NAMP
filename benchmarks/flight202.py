"""R202. Check the complete archived study or stage a fresh run in a new directory."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import binomtest

from benchmarks import flight201 as stats
from benchmarks import flight201_feedback as training
from benchmarks.flight197 import table
from benchmarks.flight202_cases import EXTRA, cases
from benchmarks.flight202_same import matched
from experiments.flight197 import DISTANCES
from experiments.flight202 import ALL, MODES, POST, PRE, ROOT, TEST, TRAIN, source


def feedback(root):
    with patch.multiple(training, TRAIN=TRAIN, TEST=TEST, LIMITS=MODES, source=source):
        return training.feedback(root)


def summary(rows):
    def totals(seq):
        return {**stats.summary(seq), **{k: sum(r[k] for r in seq) for k in EXTRA}}

    for arm in ALL:
        group = [r for r in rows if r["arm"] == arm]
        for label in (
            "all",
            *DISTANCES,
            "middle_far",
            "a",
            "b",
            "initial_hit",
            "initial_miss",
            "fine_reached",
            "fine_missed",
        ):

            def match(r):
                return label in (
                    "all",
                    r["distance"],
                    r["group"],
                    "initial_hit" if r["start"] else "initial_miss",
                    "fine_reached" if r["start_fine_only"] else "fine_missed",
                ) or (label == "middle_far" and r["distance"] > DISTANCES[0])

            yield dict(arm=arm, subset=label, **totals(list(filter(match, group))))


def contrasts():
    for group in (PRE, POST):
        for m in group[1:]:
            yield m, group[0]
        for m in group[2:5]:
            yield m, group[1]
        for m in group[3:5]:
            yield m, group[2]
        for m in group[:5]:
            yield m, "fine"
    yield "fine_first", "k1"
    yield "consecutive", "fine_first"
    for m in POST:
        yield m, m.removeprefix("trained_")


def effects(rows):
    # Paired seed blocks, stratified by A/B stream, always resampling all related distances.
    n = len(TEST)
    weights = np.ones((10001, n))
    rng = np.random.default_rng(202)
    for index in (np.arange(0, n, 2), np.arange(1, n, 2)):
        weights[1:, index] = rng.multinomial(
            len(index), np.full(len(index), 1 / len(index)), size=len(weights) - 1
        )
    columns = (
        "calls",
        "cpu",
        "decisions",
        "expansions",
        "passes",
        "first_wind",
        "last_wind",
        "best_wind",
    )
    arrays = {}
    for arm in ALL:
        seq = [r for r in rows if r["arm"] == arm]
        assert [(r["seed"], r["distance"]) for r in seq] == [
            (c, d) for c in TEST for d in DISTANCES
        ]
        arrays[arm] = np.asarray(
            [[int(r["event"] == 1), *(r[k] for k in columns)] for r in seq], float
        ).reshape(n, 3, -1)

    slices = {
        **{d: slice(i, i + 1) for i, d in enumerate(DISTANCES)},
        "middle_far": slice(1, 3),
        "all": slice(None),
    }
    for label, selection in slices.items():
        metrics = {}
        for arm, values in arrays.items():
            sample = values[:, selection, :]
            count = sample.shape[0] * sample.shape[1]
            succ, calls, cpu, d, exp, p, first, last, best = (weights @ sample.sum(axis=1)).T
            metrics[arm] = dict(
                success_pp=succ * 100 / count,
                calls=calls / d,
                cpu_ms=1000 * cpu / d,
                task_calls=calls / count,
                task_ms=cpu * 1000 / count,
                expansions=exp / p,
                first_wind=first / count,
                last_wind=last / count,
                best_wind=best / count,
            )
        for left, right in contrasts():
            x = arrays[left][:, selection, 0] - arrays[right][:, selection, 0]
            win, loss = int((x > 0).sum()), int((x < 0).sum())
            exact = ""
            if label in DISTANCES:
                exact = binomtest(win, win + loss).pvalue if win + loss else 1.0
            diffs = {}
            for key, a in metrics[left].items():
                delta = a - metrics[right][key]
                lo, hi = np.quantile(delta[1:], [0.025, 0.975])
                diffs.update({key: delta[0], key + "_lo": lo, key + "_hi": hi})
            yield dict(
                left=left,
                right=right,
                subset=label,
                n=x.size,
                wins=win,
                losses=loss,
                ties=x.size - win - loss,
                exact_p=exact,
                **diffs,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--stage", type=Path, help="Archive fresh raw closed loops and write tables"
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--part", choices=("full", "flight", "same"), default="full")
    args = parser.parse_args()
    tables = {}
    if args.part != "same":
        rows = cases(args.root, args.stage, args.workers)
        tables = feedback(args.root)
        for i, distance in enumerate(DISTANCES):
            tables[f"flights_{i}"] = [r for r in rows if r["distance"] == distance]
        tables.update(
            summary=list(summary(rows)),
            paired=list(effects(rows)),
            budgets=list(stats.budgets(rows, tables["episodes_train"])),
        )
        print(
            "Verified",
            len(rows),
            "flights,",
            sum(r["passes"] for r in rows),
            "passes,",
            sum(r["decisions"] for r in rows),
            "decisions,",
            len(tables["episodes_train"]),
            "training episodes,",
            len(tables["pairs_train"]),
            "pairs.",
            flush=True,
        )
    if args.part != "flight":
        tables.update(matched(args.root, args.workers))
        print(
            "Verified",
            len(tables["matched_fixed"]),
            "states,",
            sum(r["decisions"] for r in tables["matched_budgets"]),
            "timed plans.",
            flush=True,
        )
    for name, rows in tables.items():
        table(args.root / (name + ".csv"), rows, bool(args.stage))
    print("R202", len(tables), "tables", "written" if args.stage else "checked")


if __name__ == "__main__":
    main()
