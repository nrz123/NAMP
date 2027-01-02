"""Diagnostic only. Compare two frozen feedback routes on fresh common futures."""

import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import read
from benchmarks.flight253_audit import inspect
from benchmarks.flight255 import COLUMNS, designs
from benchmarks.flight255_audit import proposal, rerank
from benchmarks.flight255_repeats import REPEATS as DRAWS
from benchmarks.flight255_repeats import draw as wind_seed
from benchmarks.flight255_repeats import effects
from namp.horizon import roll


def evaluate(job):
    key, seq, j, d = job
    scene, seed, task = key
    result = []
    z = d["stress_pair"]

    def compare(env, g, fs, d, r, hits, controls, scores, winner):
        selected = rerank(env, g, fs, d, r, hits, controls, scores, winner)
        pair = [ids[0] for ids in z["tests"]]
        assert winner == pair[0]
        policies = [fs[d["ready"]["rows"][i][0]] for i in pair]
        winds = []
        old = env.wind.copy()
        for draw in range(DRAWS):
            env.resample_future(wind_seed(seed, draw))
            np.testing.assert_array_equal(env.wind[:j], old[:j])
            winds.append(env.wind[j:].copy())
        env.wind[:] = old
        # The programs update each control using the new physical state.
        # Neither can replan or change to a backup after departure.
        paths, _ = roll(
            env,
            g,
            [env.s] * (2 * DRAWS),
            [f for f in policies for _ in range(DRAWS)],
            np.tile(winds, (2, 1, 1)),
        )
        trials0, trials1 = paths[:DRAWS], paths[DRAWS:]
        assert all(q.first == controls[winner] for q in trials0)
        assert all(q.first == controls[pair[1]] for q in trials1)
        for k, (a, b) in enumerate(zip(trials0, trials1, strict=True)):
            x, y = int(a.event > 0), int(b.event > 0)
            changed = int(selected != winner)
            result.append(
                dict(
                    scene=scene,
                    seed=seed,
                    task=task,
                    step=j + 1,
                    draw=wind_seed(seed, k),
                    switched=changed,
                    base_event=a.event,
                    other_event=b.event,
                    base_steps=a.steps,
                    other_steps=b.steps,
                    Budget="success" if x else "miss",
                    R255="success" if (y if changed else x) else "miss",
                    gain=(y - x) * changed,
                )
            )
        return selected

    inspect(key, dict(designs())[scene], seq, j, d, added=proposal, rerank=compare)
    assert len(result) == DRAWS
    return result


def audit(source, out, workers):
    data = trials((source / "traces").glob("R255_*.csv"), COLUMNS)
    assert len(data) == 960
    jobs = []
    for (scene, s, t, _), seq in sorted(data.items()):
        if scene.startswith("calm"):
            continue
        for j, r in enumerate(seq):
            if r["full"] == "1":
                d = read(r)
                if d.get("stress_pair", {}).get("reason") == "tested":
                    jobs.append(((scene, s, t), seq[: j + 1], j, d))
                break
    with get_context("fork").Pool(workers) as pool:
        results = pool.map(evaluate, jobs, chunksize=4)
    out.mkdir(exist_ok=True, parents=True)
    records = [r for rows in results for r in rows]
    write(out / "pressure.csv", records)
    summary = []
    for name, x in (
        ("all", results),
        ("switched", [rows for rows in results if rows[0]["switched"]]),
    ):
        diff = [sum((r["other_event"] > 0) - (r["base_event"] > 0) for r in rows) for rows in x]
        tested = [r for rows in x for r in rows]
        summary.append(
            dict(
                scope=name,
                **effects(tested),
                better=sum(k > 0 for k in diff),
                worse=sum(k < 0 for k in diff),
                tied=diff.count(0),
                alternative_success=sum(r["other_event"] > 0 for r in tested),
            )
        )
    write(out / "pressure_summary.csv", summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    audit(args.source, args.output, args.workers)
