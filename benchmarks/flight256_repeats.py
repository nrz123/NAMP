"""Resample unobserved wind after a changed action, irrespective of the outcome."""

import argparse
import csv
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks import flight240
from benchmarks.flight233_replay import replay
from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight247_summary import sign_test
from benchmarks.flight250_effects import read
from benchmarks.flight253_repeats import reissue
from benchmarks.flight256 import COLUMNS, SCOPES, designs, flight

ARMS = ("Budget", "R255", "Hold", "R256")
REPEATS = 8
FIELDS = "scene seed task arm step calls cpu cut event height distance action post_hit full iterations".split()


def changed(source):
    # All wind-exposed cases with a different actual control at the matched
    # discovery step, before applying that control's as-yet-unseen disturbance.
    if (source / "first.csv").exists():
        return [
            (r["scene"], int(r["seed"]), r["task"], int(r["step"]))
            for r in read(source, "first")
            if any(int(r[k]) for k in ("old_switch", "held_switch", "reranked"))
            and not r["scene"].startswith("calm")
        ]
    out = []
    rows = {}
    for arm in ARMS:
        for path in (source / "traces").glob(arm + "_*.csv"):
            with path.open(newline="") as fp:
                for r in csv.DictReader(fp):
                    if r["full"] == "1" and not r["scene"].startswith("calm"):
                        key = r["scene"], int(r["seed"]), r["task"]
                        rows.setdefault((*key, arm), (int(r["step"]), r["action"]))
    for (n, s, t, a), (j, u) in sorted(rows.items()):
        if a == ARMS[0]:
            rest = [rows[n, s, t, other] for other in ARMS[1:]]
            assert all(j == k for k, _ in rest)
            if any(u != v for _, v in rest):
                out.append((n, s, t, j))
    return out


def draw(s, j):
    return 12000000 + REPEATS * s + j


def design(shard, *, selected):
    scenarios = dict(designs())
    for i, (n, s, t, step) in enumerate(selected):
        if (s - 1) % 2 != shard % 2:
            continue
        for j in range(shard // 2, REPEATS, 4):
            seed = draw(s, j)
            factory = partial(reissue, cls=scenarios[n], start=step - 1, draw=seed)
            yield n + "@" + str(seed), factory, s, t, ARMS if (j + i) % 2 else ARMS[::-1]


def archive(folder, out):
    out.mkdir(exist_ok=True, parents=True)
    for i in range(8):
        with (folder / f"{i}.csv").open(newline="") as fp:
            write(out / f"{i}.csv", [{k: r[k] for k in FIELDS} for r in csv.DictReader(fp)])


def effects(rows):
    # Cluster repetitions and both layouts of a start together. Keep the
    # observed stratum sizes and the actual number of switches per seed.
    groups = defaultdict(list)
    for r in rows:
        groups[r["seed"]].append(r["gain"])
    rng = np.random.default_rng(256)
    num = np.zeros(20000)
    den = np.zeros(20000)
    for _, seeds in SCOPES:
        ids = [s for s in seeds if s in groups]
        if not ids:
            continue
        counts = rng.multinomial(len(ids), [1 / len(ids)] * len(ids), len(num))
        num += counts @ np.array([sum(groups[s]) for s in ids])
        den += counts @ np.array([len(groups[s]) for s in ids])
    lo, hi = np.quantile(100 * num / den, [0.025, 0.975])
    return dict(
        seeds=len(groups),
        tasks=len(rows) // REPEATS,
        pairs=len(rows),
        **{a: sum(r[a] == "success" for r in rows) for a in ARMS},
        gained=sum(r["gain"] == 1 for r in rows),
        lost=sum(r["gain"] == -1 for r in rows),
        pp=100 * sum(r["gain"] for r in rows) / len(rows),
        lo=lo,
        hi=hi,
        sign_p=sign_test(rows),
    )


def audit(source, folder, out):
    primary = trials((source / "traces").glob("*.csv"), COLUMNS)
    data = trials(folder.glob("[0-7].csv"), FIELDS)
    selected = changed(source)
    assert len(data) == len(selected) * REPEATS * len(ARMS)
    episodes = []
    scenarios = dict(designs())
    for n, s, t, step in selected:
        controls = {a: primary[n, s, t, a][step - 1]["action"] for a in ARMS}
        assert len(set(controls.values())) == 2
        for j in range(REPEATS):
            seed = draw(s, j)
            factory = partial(reissue, cls=scenarios[n], start=step - 1, draw=seed)
            status = {}
            for arm in ARMS:
                seq = data[n + "@" + str(seed), s, t, arm]
                outcome, _ = replay(factory, s, t, arm, seq)
                # Interrupted decisions are failures. They have no executed
                # action, and only the verified pre-divergence prefix is paired.
                if outcome in ("calls", "cpu"):
                    assert len(seq) > step and seq[-1]["cut"] == outcome
                for k in range(step):
                    x, y = primary[n, s, t, arm][k], seq[k]
                    for field in ("action", "full", "calls", "iterations"):
                        assert x[field] == y[field]
                    if k + 1 < step:
                        for field in ("event", "post_hit", "distance", "height"):
                            assert x[field] == y[field]
                status[arm] = outcome
            episodes.append(
                dict(
                    scene=n,
                    seed=s,
                    task=t,
                    step=step,
                    draw=seed,
                    **status,
                    **{
                        a + "_different": int(controls[a] != controls["R256"])
                        for a in ARMS[:-1]
                    },
                )
            )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "episodes.csv", episodes)
    results = []
    for a in ARMS[:-1]:
        for label in ("union", "different"):
            rows = [
                dict(r, gain=int(r["R256"] == "success") - int(r[a] == "success"))
                for r in episodes
                if label == "union" or r[a + "_different"]
            ]
            if rows:
                results.append(dict(reference=a, scope=label, **effects(rows)))
    write(out / "summary.csv", results)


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
        selected = changed(args.source)
        print("selected", len(selected), flush=True)
        run = partial(flight240.run, design=partial(design, selected=selected), rollout=flight)
        flight240.main(args.root, args.folder, args.parity, None, runner=run)
    elif args.archive:
        archive(args.folder, args.output)
    else:
        audit(args.source, args.folder, args.output or args.folder)
