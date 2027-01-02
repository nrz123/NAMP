"""Resample only unobserved wind from the first different action in discordant pairs."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks import flight240
from benchmarks.flight233_replay import replay
from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight242_summary import same_history
from benchmarks.flight250_effects import read
from benchmarks.flight253 import COLUMNS, NAMP, designs, flight

REPEATS = 16


def changed(source):
    rows = [r for r in read(source, "pairs") if r["reference"] == "R252" and int(r["gain"])]
    assert len(rows) == 14 and all(int(r["action_step"]) > 0 for r in rows)
    return rows


def reissue(s, t, *, cls, start, draw):
    env = cls(s, t)
    original = env.wind.copy()
    # Only the disturbance generator reads the step index. The entire controller
    # and physical rollout will restart at the original state, with fresh caches.
    assert env.steps == 0
    env.steps = start
    env.resample_future(draw)
    env.steps = 0
    np.testing.assert_array_equal(original[:start], env.wind[:start])
    assert np.any(original[start:] != env.wind[start:])
    return env


def design(shard, *, source):
    scenarios = dict(designs())
    for k, r in enumerate(changed(source)):
        s, t, n = int(r["seed"]), r["task"], r["scene"]
        if (s - 1) % 2 != shard % 2:
            continue
        for j in range(shard // 2, REPEATS, 4):
            seed = 7200000 + REPEATS * k + j
            factory = partial(
                reissue, cls=scenarios[n], start=int(r["action_step"]) - 1, draw=seed
            )
            yield n + "@" + str(seed), factory, s, t, NAMP if (j + k) % 2 else NAMP[::-1]


def audit(source, folder, out):
    old = trials((source / "traces").glob("*.csv"), COLUMNS)
    data = trials(folder.glob("[0-7].csv"), COLUMNS)
    assert len(data) == len(changed(source)) * REPEATS * len(NAMP)
    summary = []
    episodes = []
    for i, r in enumerate(changed(source)):
        s, t, n = int(r["seed"]), r["task"], r["scene"]
        base = dict(
            scene=n, seed=s, task=t, original=int(r["gain"]), diverge=int(r["action_step"])
        )
        results = []
        for j in range(REPEATS):
            seed = 7200000 + REPEATS * i + j
            factory = partial(
                reissue, cls=dict(designs())[n], start=base["diverge"] - 1, draw=seed
            )
            outcomes = {}
            for arm in NAMP:
                seq = data[n + "@" + str(seed), s, t, arm]
                score, _ = replay(factory, s, t, arm, seq)
                assert score not in ("calls", "cpu")
                for k in range(base["diverge"]):
                    a, b = old[n, s, t, arm][k], seq[k]
                    if k + 1 < base["diverge"]:
                        same_history(a, b, ("scene",))
                    else:
                        for field in ("action", "full", "calls", "iterations"):
                            assert a[field] == b[field]
                outcomes[arm] = score
            gain = int(outcomes["R253"] == "success") - int(outcomes["R252"] == "success")
            results.append(dict(**base, draw=seed, **outcomes, gain=gain))
        episodes.extend(results)
        summary.append(
            dict(
                **base,
                n=REPEATS,
                **{a: sum(x[a] == "success" for x in results) for a in NAMP},
                gained=sum(x["gain"] == 1 for x in results),
                lost=sum(x["gain"] == -1 for x in results),
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "episodes.csv", episodes)
    write(out / "summary.csv", summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--parity", type=int, choices=(0, 1))
    args = ap.parse_args()
    if args.root:
        assert args.parity is not None
        run = partial(flight240.run, design=partial(design, source=args.source), rollout=flight)
        flight240.main(args.root, args.folder, args.parity, None, runner=run)
    else:
        audit(args.source, args.folder, args.output or args.folder)
