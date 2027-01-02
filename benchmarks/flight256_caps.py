"""Actual tighter decision budgets on a pinned CPU, stopping on first overrun."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path

from benchmarks.flight233_replay import replay
from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight246 import flight as planned
from benchmarks.flight247 import SHARING
from benchmarks.flight249_serial import rerun
from benchmarks.flight251_cem import rollout
from benchmarks.flight256 import ARMS, COLUMNS, NAMP, SCOPES, cases, designs
from experiments.flight256 import make

CAPS = {"default": (8000, 3.0), "calls": (512, 3.0), "cpu": (8000, 0.150)}
N = 8 * len(SCOPES)


def subset(parity):
    seeds = {x for _, ids in SCOPES for x in ids[:2]}
    for shard in range(parity, 8, 2):
        for case in cases(shard):
            if case[2] in seeds:
                yield case


def design(parity):
    for i, (name, cls, s, t, _) in enumerate(subset(parity)):
        k = (i + parity) % len(ARMS)
        order = ARMS[k:] + ARMS[:k]
        if (i // len(ARMS)) % 2:
            order = order[::-1]
        caps = tuple(CAPS) if (s + int(t == "still")) % 2 else tuple(reversed(CAPS))
        yield name, cls, s, t, [f"{a}_{b}" for b in caps for a in order]


def limited(seed, env, a, cls, *, budget):
    p = make(seed, env, a, cls)
    env.call_budget, env.cpu_budget = budget
    return p


def dispatch(base, name, cls, s, t, method):
    a, b = method.split("_")
    budget = CAPS[b]
    if a in NAMP:
        run = planned(
            base, name, cls, s, t, a, factory=partial(limited, budget=budget), counters=SHARING
        )
    else:
        run = rollout(base, name, cls, s, t, a, rounds=1 if a == "S12" else 2, budget=budget)
    for r in run:
        r["arm"] = method
        yield r


def audit(folder):
    data = trials(folder.glob("stream*.csv"), COLUMNS)
    keys = {(name, s, t, a) for i in (0, 1) for name, _, s, t, arms in design(i) for a in arms}
    assert set(data) == keys and len(keys) == N * len(CAPS) * len(ARMS)
    records = []
    for (name, s, t, method), rows in sorted(data.items()):
        a, b = method.split("_")
        calls, seconds = CAPS[b]
        outcome, err = replay(dict(designs())[name], s, t, a, rows)
        for r in rows:
            assert int(r["calls"]) <= calls
            if not r["cut"]:
                assert float(r["cpu"]) <= seconds
        records.append(
            dict(
                scene=name,
                seed=s,
                task=t,
                arm=a,
                budget=b,
                outcome=outcome,
                step=len(rows),
                error=round(float(err), 10),
                calls=sum(int(r["calls"]) for r in rows),
                cpu=round(sum(float(r["cpu"]) for r in rows), 8),
            )
        )
    totals = []
    for b in CAPS:
        for a in ARMS:
            rows = [r for r in records if r["budget"] == b and r["arm"] == a]
            counts = Counter(r["outcome"] for r in rows)
            assert len(rows) == N
            totals.append(
                dict(
                    budget=b,
                    arm=a,
                    n=len(rows),
                    **{
                        k: counts[k]
                        for k in ("success", "post", "limit", "boundary", "calls", "cpu")
                    },
                )
            )
    return records, totals


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--root", type=Path)
    args = ap.parse_args()
    if args.root:
        rerun(args.root, args.folder, design=design, rollout=dispatch)
    records, totals = audit(args.folder)
    args.output.mkdir(exist_ok=True, parents=True)
    write(args.output / "episodes.csv", records)
    write(args.output / "summary.csv", totals)
