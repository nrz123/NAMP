"""Exploratory CEM cost curve and independent recomputation of the 24-plan arm."""

import argparse
from multiprocessing import get_context
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight240 import run
from benchmarks.flight242_summary import compare, same_history
from benchmarks.flight247 import COLUMNS, cases, designs
from benchmarks.flight247_reference import cem
from benchmarks.flight247_summary import SCOPES, audit_episode, differences, ratios, totals

ARMS = ("CEM8", "CEM16", "CEM")


def design(shard):
    for scene, cls, seed, task, _ in cases(shard):
        n = (seed + int(task == "still")) % 3
        yield scene, cls, seed, task, ARMS[n:] + ARMS[:n]


def rollout(base, scene, cls, seed, task, arm):
    yield from cem(scene, cls, seed, task, int(arm[3:] or 24))


def simulate(args):
    folder, shard = args
    run(None, folder, shard, design=design, rollout=rollout)


def measure(output, workers):
    output.mkdir(exist_ok=True, parents=True)
    with get_context("fork").Pool(workers) as pool:
        pool.map(simulate, [(output, i) for i in range(8)])


def audit(folder, main, output):
    from benchmarks.flight242_summary import save_traces
    from benchmarks.flight247 import STRESS

    base = trials((main / "traces").glob("*.csv"), COLUMNS)
    data = trials(folder.glob("*.csv"), COLUMNS)
    keys = sorted((name, seed, task) for i in range(8) for name, _, seed, task, _ in cases(i))
    assert set(data) == {(*k, a) for k in keys for a in ARMS}
    sims = dict(designs())
    episodes, pairs, summary, resources, contrasts = [], [], [], [], []
    for key in keys:
        cls = sims[key[0]]
        seq = {a: data[(*key, a)] for a in ARMS}
        seq["R247"] = base[(*key, "R247")]
        for a, b in zip(seq["CEM"], base[(*key, "CEM")], strict=True):
            same_history(a, b)
        for arm, n in zip(ARMS, (8, 16, 24), strict=True):
            for i, r in enumerate(seq[arm]):
                assert 0 < int(r["calls"]) <= 2 * n * (16 - i)
        results = {a: audit_episode(key, cls, a, rows) for a, rows in seq.items()}
        for a, r in results.items():
            episodes.append(
                {
                    k: r[k]
                    for k in (
                        "scene",
                        "seed",
                        "task",
                        "arm",
                        "outcome",
                        "error",
                        "executed",
                        "calls",
                        "cpu",
                        "over150ms",
                    )
                }
            )
        pairs.extend(compare(key, a, "R247", seq, results) for a in ARMS)
    for name, seeds in SCOPES:
        items = [r for r in episodes if r["seed"] in seeds]
        for a in (*ARMS, "R247"):
            records = [r for r in items if r["arm"] == a]
            total = totals(name, a, records)
            summary.append({k: v for k, v in total.items() if v != ""})
            if a == "R247":
                continue
            part = [r for r in pairs if r["reference"] == a and r["seed"] in seeds]
            contrasts.append(differences(name, part))
            complete = {(r["scene"], r["seed"], r["task"]) for r in part if not r["cut"]}
            chosen = [
                r
                for r in items
                if r["arm"] in (a, "R247") and (r["scene"], r["seed"], r["task"]) in complete
            ]
            if chosen:
                resources.extend(ratios(name, seeds, a, chosen, ("cpu", "calls", "executed")))
    output.mkdir(parents=True, exist_ok=True)
    save_traces(data, output, STRESS)
    for name, rows in (
        ("summary", summary),
        ("episodes", episodes),
        ("pairs", pairs),
        ("costs", resources),
        ("contrasts", contrasts),
    ):
        write(output / (name + ".csv"), rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--main", type=Path)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.main and args.output:
        audit(args.folder, args.main, args.output)
    elif args.main or args.output:
        ap.error("audit requires --main and --output")
    else:
        measure(args.folder, args.workers)
