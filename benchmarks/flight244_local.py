"""Offline persistence under observed wind prefixes and independent future winds."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import action, read
from benchmarks.flight243_local import witnesses
from benchmarks.flight244 import COLUMNS, SEEDS
from namp.timed_review import corrections
from scenarios.flight244 import ConfidenceFlight

DRAWS = 16


def follow(env, g, policy, winds):
    """Continue the same feedback from the real state without further replanning."""
    n = len(winds)
    x = np.repeat(env.s[None, :], n, axis=0)
    y = np.zeros(n, dtype=int)
    gap = np.ones(n)
    for k in range(policy.remaining):
        idx = np.flatnonzero(y == 0)
        if not len(idx):
            break
        actions = [policy.action(g, x[j], k) for j in idx]
        x[idx] = env.predict_many(x[idx], actions)
        x[idx, 6:9] += winds[idx, k]
        y[idx] = [env.event(s) for s in x[idx]]
        gap[idx] = np.minimum(gap[idx], [g.clearance(s) for s in x[idx]])
    return y, gap


def observe(env, g, expected, local, offset):
    left = env.limit - env.steps
    opts = list(corrections(left))
    proof = local.get("probe")
    if proof:
        calls = 0
        for k, (events, gaps) in enumerate(proof["samples"]):
            batch = g.impulses(env.s, expected, left, k)
            for i, j in enumerate(proof["indices"]):
                before = env.calls
                y, gap = follow(env, g, opts[j], batch)
                # The online code starts from an already paid first endpoint.
                calls += env.calls - before - len(batch)
                np.testing.assert_array_equal(y, events[i])
                np.testing.assert_allclose(gap, gaps[i], rtol=0, atol=1e-10)
        assert calls == proof["calls"]
    actual = env.wind[env.steps :].copy()
    winds = np.zeros((4 + DRAWS, left, 3))
    for k in range(1, 4):
        winds[k - 1, :k] = actual[:k]
    winds[3] = actual
    try:
        for i in range(DRAWS):
            env.resample_future(offset + i)
            winds[4 + i] = env.wind[env.steps :]
    finally:
        env.wind[env.steps :] = actual
    selected = local["accepted"]
    first = proof["indices"][0] if proof else selected
    recovery = local.get("recovery")
    if recovery:
        first = recovery["indices"][0]
    extra = recovery["indices"] if recovery else ()
    for j in dict.fromkeys((first, selected, *extra)):
        if j < 0:
            continue
        y, gap = follow(env, g, opts[j], winds)
        yield dict(
            option=j,
            nominal=int(first == j),
            used=int(selected == j),
            first=int(y[0] == 1),
            first_safe=int(y[0] == 1 and gap[0] >= 0.12),
            first_three=int(np.all(y[:3] == 1)),
            held=int(y[3] == 1),
            held_failure=int(y[3] < 0),
            new_wins=int((y[4:] == 1).sum()),
            new_failures=int((y[4:] < 0).sum()),
        )


def collect(data):
    scenes = dict(courses())
    for (scene, seed, task, arm), seq in sorted(data.items()):
        if arm not in ("R243", "R244") or not any("local" in read(r) for r in seq):
            continue
        env = scenes[scene](seed, task)
        env.call_budget = 8000
        g = ConfidenceFlight(env)
        expected = None
        for i, r in enumerate(seq):
            if r["cut"]:
                break
            env.begin()
            d = read(r)
            if "local" in d:
                local = d["local"]
                witnesses(env, g, expected, local)
                offset = (
                    500000000
                    + (
                        (seed - 263101) * 16
                        + list(scenes).index(scene) * 2
                        + int(task == "still")
                    )
                    * 256
                    + i * DRAWS
                )
                nxt = seq[i + 1] if i + 1 < len(seq) else None
                for metrics in observe(env, g, expected, local, offset):
                    yield dict(
                        scene=scene,
                        seed=seed,
                        task=task,
                        arm=arm,
                        step=i + 1,
                        scope="primary" if seed in SEEDS else "replication",
                        reason=local["reason"],
                        next_full=int(nxt["full"])
                        if nxt and not nxt["cut"] and metrics["used"]
                        else "",
                        offset=offset,
                        **metrics,
                    )
            u = action(r)
            expected = env.predict(env.s, u)
            env.step(u)


def run(folder, dest):
    rows = list(collect(trials(folder.glob("*.csv"), COLUMNS)))
    save(rows, dest)


def save(rows, dest):
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "local.csv", rows)
    groups = defaultdict(list)
    for r in rows:
        for group in ("nominal", "used"):
            if r[group]:
                groups[r["scope"], r["arm"], group].append(r)
    outputs = []
    for (scope, arm, group), part in sorted(groups.items()):
        counts = {
            k: sum(r[k] for r in part)
            for k in (
                "first",
                "first_safe",
                "first_three",
                "held",
                "held_failure",
                "new_wins",
                "new_failures",
            )
        }
        outputs.append(
            dict(
                scope=scope,
                arm=arm,
                group=group,
                n=len(part),
                next_checked=sum(r["next_full"] != "" for r in part) if group == "used" else "",
                next_full=sum(r["next_full"] or 0 for r in part) if group == "used" else "",
                draws=len(part) * DRAWS,
                **counts,
            )
        )
    write(dest / "persistence.csv", outputs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    run(args.folder, args.dest)
