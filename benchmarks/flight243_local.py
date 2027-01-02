"""Re-simulate logged local witnesses from the real position with no future wind."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import action, read
from benchmarks.flight243 import COLUMNS
from namp.timed_review import corrections
from scenarios.flight243 import TimedFlight


def witnesses(env, g, expected, local):
    left = env.limit - env.steps
    assert not g.urgent(env.s)
    options = list(corrections(left))
    for j, gap, margin, spare, slack, u in local["routes"]:
        f = options[j]
        state = env.s
        assert list(f.action(g, state)) == u
        path = []
        for i in range(f.remaining):
            state = env.predict(state, f.action(g, state, i))
            path.append(state)
            if env.event(state):
                break
        assert env.event(state) == 1 and spare == left - len(path)
        safety = min(1.0, min(g.clearance(x) for x in path))
        near = g.risk(path[:5], expected, env.s)[0] if len(path) >= 2 else 1.0
        np.testing.assert_allclose(
            (gap, margin, slack), (safety, g.margin(state), near), atol=1e-10, rtol=0
        )


def run(folder, dest):
    outputs = []
    scenes = dict(courses())
    data = trials(folder.glob("*.csv"), COLUMNS)
    for (scene, seed, task, arm), rows in sorted(data.items()):
        if arm != "R243" or not any("local" in read(r) for r in rows):
            continue
        env = scenes[scene](seed, task)
        g = TimedFlight(env)
        expected = None
        last = rows[-1]
        outcome = last["cut"] or (
            "success"
            if last["event"] == "1"
            else "post"
            if last["post_hit"] == "1"
            else "boundary"
            if last["event"] == "-1"
            else "limit"
        )
        for i, r in enumerate(rows):
            if r["cut"]:
                break
            env.begin()
            d = read(r)
            if "local" in d:
                local = d["local"]
                witnesses(env, g, expected, local)
                chosen = local["accepted"]
                chosen_row = next((t for t in local["routes"] if t[0] == chosen), None)
                outputs.append(
                    dict(
                        scene=scene,
                        seed=seed,
                        task=task,
                        step=i + 1,
                        reason=local["reason"],
                        calls=local["calls"],
                        hits=len(local["routes"]),
                        accepted=chosen,
                        spare=chosen_row[3] if chosen_row else "",
                        slack=chosen_row[4] if chosen_row else "",
                        next_full=rows[i + 1]["full"]
                        if i + 1 < len(rows) and not rows[i + 1]["cut"]
                        else "",
                        outcome=outcome,
                    )
                )
            u = action(r)
            expected = env.predict(env.s, u)
            env.step(u)
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "local.csv", outputs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    run(args.folder, args.dest)
