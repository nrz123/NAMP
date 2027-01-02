"""Fresh wind experiments conditional only on a changed first control, before any kick."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks import flight240 as runner
from benchmarks import flight242_summary as paired
from benchmarks import flight249_summary as old
from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight247_summary import sign_test
from benchmarks.flight250 import COLUMNS, cases, designs, flight
from benchmarks.flight250_summary import inspect
from scenarios.flight250 import DriftFlight

BOTH = ("R250L", "R250")
DRAWS = 8


def wind_seed(seed, j):
    return 12500000 + DRAWS * seed + j


def fresh(cls, j):
    class Replay(cls):
        def __init__(self, seed, task):
            super().__init__(seed, task)
            self.resample_future(wind_seed(seed, j))

    return Replay


def selected(data):
    keys = [(scene, s, t) for i in range(8) for scene, _, s, t, _ in cases(i)]
    assert len(keys) == 704
    for key in sorted(keys):
        x, y = [data[(*key, a)][0] for a in BOTH]
        if not (x["cut"] or y["cut"]) and x["action"] != y["action"]:
            assert x["step"] == y["step"] == "1" and x["full"] == y["full"] == "1"
            yield key


def design(shard, *, starts):
    envs = dict(designs())
    for name, s, t in starts:
        if (s - 1) % 2 != shard % 2:
            continue
        for j in range(shard // 2, DRAWS, 4):
            yield f"{name}_{j}", fresh(envs[name], j), s, t, BOTH if j % 2 else BOTH[::-1]


def analyze(source, folder, out):
    base = trials(source.glob("*.csv"), COLUMNS)
    starts = list(selected(base))
    data = trials(folder.glob("*.csv"), COLUMNS)
    assert set(data) == {
        (f"{name}_{j}", s, t, a) for name, s, t in starts for j in range(DRAWS) for a in BOTH
    }
    envs = dict(designs())
    pairs = []
    by_start = []
    for name, s, t in starts:
        key = name, s, t
        seen = {envs[name](s, t).wind.tobytes()}
        for j in range(DRAWS):
            cls = fresh(envs[name], j)
            env = cls(s, t)
            assert env.wind.tobytes() not in seen
            seen.add(env.wind.tobytes())
            np.testing.assert_array_equal(env.s, envs[name](s, t).s)
            seq = {a: data[f"{name}_{j}", s, t, a] for a in BOTH}
            results = {}
            for arm, rows in seq.items():
                if not rows[0]["cut"]:
                    paired.same_history(base[(*key, arm)][0], rows[0], ("scene",))
                results[arm] = old.episode(
                    key, cls, arm, rows, guidance=DriftFlight, inspect=inspect
                )
            pair = paired.compare(key, *BOTH, seq, results)
            pairs.append(dict(pair, draw=j, wind_seed=wind_seed(s, j)))
        rows = pairs[-DRAWS:]
        by_start.append(
            dict(
                scene=name,
                seed=s,
                task=t,
                draws=DRAWS,
                original_gain=int(base[(*key, "R250")][-1]["event"] == "1")
                - int(base[(*key, "R250L")][-1]["event"] == "1"),
                before=sum(r["before"] == "success" for r in rows),
                after=sum(r["after"] == "success" for r in rows),
                gained=sum(r["gain"] == 1 for r in rows),
                lost=sum(r["gain"] == -1 for r in rows),
                cuts=sum(r["cut"] for r in rows),
            )
        )
    weights = Counter(r["seed"] for r in pairs)
    gain = Counter()
    for r in pairs:
        gain[r["seed"]] += r["gain"]
    groups = np.array([[gain[k], weights[k]] for k in sorted(weights)])
    counts = np.random.default_rng(250).multinomial(
        len(weights), [1 / len(weights)] * len(weights), 20000
    )
    u, v = (counts @ groups).T
    lo, hi = np.quantile(100 * u / v, [0.025, 0.975])
    totals = {
        k: sum(r[k] for r in by_start) for k in ("before", "after", "gained", "lost", "cuts")
    }
    result = dict(
        starts=len(starts),
        seeds=len(weights),
        pairs=len(pairs),
        **totals,
        pp=100 * sum(gain.values()) / len(pairs),
        lo=lo,
        hi=hi,
        sign_p=sign_test(pairs),
    )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "pairs.csv", pairs)
    write(out / "starts.csv", by_start)
    write(out / "summary.csv", [result])
    print(result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--parity", type=int, choices=(0, 1))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.root and args.parity is not None and not args.out:
        keys = list(selected(trials(args.source.glob("*.csv"), COLUMNS)))
        print(len(keys), flush=True)
        run = partial(runner.run, design=partial(design, starts=keys), rollout=flight)
        runner.main(args.root, args.folder, args.parity, None, runner=run)
    elif args.out and not args.root and args.parity is None:
        analyze(args.source, args.folder, args.out)
    else:
        ap.error("specify --root with --parity for new trials or --out for replay")
