"""Reissue unobserved gusts at the first executed action disagreement."""

import argparse
import csv
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks import flight240, flight258_calibration
from benchmarks.flight233_replay import replay
from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight247_summary import sign_test
from benchmarks.flight253_repeats import reissue
from benchmarks.flight256_repeats import FIELDS, archive
from benchmarks.flight258 import COLUMNS, designs, flight

COMPARISONS = (("Pace", "Trust"), ("Trust", "R258"), ("R256", "R258"))
LIMIT = 64
N = 4


def selected(source):
    # Selection is independent of outcomes. Include small action differences.
    tapes = defaultdict(list)
    for arm in ("Pace", "Trust", "R258", "R256"):
        for f in sorted((source / "traces").glob(arm + "_*.csv")):
            with f.open(newline="") as fp:
                for r in csv.DictReader(fp):
                    if not r["scene"].startswith("calm"):
                        tapes[r["scene"], int(r["seed"]), r["task"], arm].append(
                            (int(r["step"]), r["action"])
                        )
    for comp, (a, b) in enumerate(COMPARISONS):
        eligible = []
        for n, s, t, k in sorted(tapes):
            if k != a:
                continue
            one, two = sorted(tapes[n, s, t, a]), sorted(tapes[n, s, t, b])
            for (step, x), (j, y) in zip(one, two):
                assert step == j
                if x != y and x and y:
                    eligible.append((comp, n, s, t, j))
                    break
        rng = np.random.default_rng(25800 + comp)
        for i in sorted(rng.choice(len(eligible), min(LIMIT, len(eligible)), replace=False)):
            yield eligible[i]


def draw(index, j):
    return 18500000 + N * index + j


def design(shard, *, sample):
    classes = dict(designs())
    for i, (comp, n, s, t, j) in enumerate(sample):
        if (s - 1) % 2 != shard % 2:
            continue
        seed = draw(i, shard // 2)
        cls = partial(reissue, cls=classes[n], start=j - 1, draw=seed)
        arms = COMPARISONS[comp]
        yield n + "@" + str(seed), cls, s, t, arms if (i + shard // 2) % 2 else arms[::-1]


def summary(rows):
    for a, b in COMPARISONS:
        part = [r for r in rows if r["reference"] == a]
        groups = defaultdict(list)
        for r in part:
            groups[r["seed"]].append(r["gain"])
        # Keep all sampled layouts and repeated gusts of the same seed together.
        rng = np.random.default_rng(258)
        weights = rng.multinomial(len(groups), [1 / len(groups)] * len(groups), 20000)
        effects = weights @ np.array([sum(v) for v in groups.values()])
        counts = weights @ np.array([len(v) for v in groups.values()])
        lo, hi = np.quantile(100 * effects / counts, [0.025, 0.975])
        yield dict(
            reference=a,
            comparison=b,
            seeds=len(groups),
            tasks=len(part) // N,
            pairs=len(part),
            before=sum(r["before"] == "success" for r in part),
            after=sum(r["after"] == "success" for r in part),
            gained=sum(r["gain"] == 1 for r in part),
            lost=sum(r["gain"] == -1 for r in part),
            pp=100 * sum(r["gain"] for r in part) / len(part),
            lo=lo,
            hi=hi,
            sign_p=sign_test(part),
            cuts=sum(r["cut"] for r in part),
        )


def audit(source, folder, out):
    sample = list(selected(source))
    main = trials((source / "traces").glob("*.csv"), COLUMNS)
    data = trials(folder.glob("[0-7].csv"), FIELDS)
    assert len(data) == len(sample) * N * 2
    rows = []
    for i, (comp, n, s, t, step) in enumerate(sample):
        a, b = COMPARISONS[comp]
        assert all(
            main[n, s, t, a][j]["action"] == main[n, s, t, b][j]["action"]
            for j in range(step - 1)
        )
        assert main[n, s, t, a][step - 1]["action"] != main[n, s, t, b][step - 1]["action"]
        for j in range(N):
            seed = draw(i, j)
            cls = partial(reissue, cls=dict(designs())[n], start=step - 1, draw=seed)
            status = {}
            for arm in (a, b):
                seq = data[n + "@" + str(seed), s, t, arm]
                outcome, _ = replay(cls, s, t, arm, seq)
                for k in range(step):
                    x, y = main[n, s, t, arm][k], seq[k]
                    for field in ("action", "full", "calls", "iterations"):
                        assert x[field] == y[field]
                    if k + 1 < step:
                        for field in ("event", "post_hit", "distance", "height"):
                            assert x[field] == y[field]
                status[arm] = outcome
            rows.append(
                dict(
                    scene=n,
                    seed=s,
                    task=t,
                    step=step,
                    draw=seed,
                    reference=a,
                    comparison=b,
                    before=status[a],
                    after=status[b],
                    gain=int(status[b] == "success") - int(status[a] == "success"),
                    cut=int(any(v in ("calls", "cpu") for v in status.values())),
                )
            )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "episodes.csv", rows)
    write(out / "summary.csv", list(summary(rows)))


def with_chart(base, folder, shard, *, sample, charts):
    flight240.run(base, folder, shard, design=partial(design, sample=sample), rollout=flight)
    flight258_calibration.scales(base, folder, shard, charts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--parity", type=int, choices=(0, 1))
    ap.add_argument("--archive", action="store_true")
    args = ap.parse_args()
    if args.root:
        assert args.parity is not None
        sample = list(selected(args.source))
        print("selected", len(sample), flush=True)
        run = partial(
            with_chart, sample=sample, charts=list(flight258_calibration.selection(args.source))
        )
        flight240.main(args.root, args.folder, args.parity, None, runner=run)
    elif args.archive:
        archive(args.folder, args.output)
        charts = []
        for path in sorted(args.folder.glob("scale*.csv")):
            with path.open(newline="") as fp:
                charts.extend(csv.DictReader(fp))
        write(args.output / "scales.csv", charts)
    else:
        audit(args.source, args.folder, args.output or args.folder)
