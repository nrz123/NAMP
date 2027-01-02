"""Diagnostic at the first differing action. No claim about subsequent closed-loop outcomes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import action, read
from benchmarks.flight248_support import decode
from benchmarks.flight249 import COLUMNS, designs
from namp.rolling_recovery import merit, programs, rank, winner
from scenarios.flight248 import PassageFlight


def stress(env, g, options, left):
    # The old scoring rule may present different finalists to the common shocks.
    # Integrate each starting at the same observed state, with no execution wind.
    wind = g.sequence(env.s, left)
    samples = []
    for f in options:
        states = np.repeat(env.s[None], 2, axis=0)
        live = [0, 1]
        gap = np.ones(2)
        events = np.zeros(2, dtype=int)
        for t in range(f.remaining):
            controls = [f.action(g, states[i], t) for i in live]
            x = env.predict_many(states[live], controls)
            g.kick(x, wind[live, t])
            states[live] = x
            for i in live:
                gap[i] = min(gap[i], g.clearance(states[i]))
                events[i] = env.event(states[i])
            live = [i for i in live if not events[i]]
            if not live:
                break
        samples.append([events.tolist(), gap.tolist()])
    return samples


def rescore(env, z, prior):
    left = env.limit - env.steps
    g = PassageFlight(env)
    g.scale = z["scale"]
    variants = list(programs(left, z["section"][3], z["bias"]))
    options = [prior if j == -1 else variants[j] for j in z["sources"]]
    if z["draws"]:
        samples = stress(env, g, [options[i] for i in z["ids"]], left)
        np.testing.assert_allclose(samples, z["draws"], atol=1.0e-9, rtol=0)
    old = [[merit(n, gap, m, left), n, gap, m, u] for _, n, gap, m, u in z["rows"]]
    ids = rank(old)
    samples = None
    if ids and not z["secure"] and old[ids[0]][2] < 0.22 and left >= 3:
        samples = stress(env, g, [options[i] for i in ids], left)
    j = winner(old, ids, samples)
    return old[j][4] if j >= 0 else None


def collect(folder):
    data = trials((folder / "traces").glob("*.csv"), COLUMNS)
    with (folder / "pairs.csv").open(newline="") as fp:
        pairs = list(csv.DictReader(fp))
    for pair in pairs:
        i = int(pair["action_step"]) - 1
        if pair["reference"] != "R248" or i < 0 or int(pair["cut"]):
            continue
        name, s, t = pair["scene"], int(pair["seed"]), pair["task"]
        before, after = (data[name, s, t, a] for a in ("R248", "R249"))
        env = dict(designs())[name](s, t)
        for a, b in zip(before[:i], after[:i], strict=True):
            assert action(a) == action(b)
            env.step(action(b))
        original = action(before[i])
        actual = action(after[i])
        z = read(after[i]).get("roll")
        result = "search"
        if z and z["chosen"] >= 0:
            previous = after[i - 1]["policy"] if i else ""
            prior = decode(json.loads(previous)) if previous else None
            control = rescore(env, z, prior)
            if control is None:
                result = "fallback"
            elif control == original:
                result = "matches_R248"
            elif control == actual:
                result = "unchanged"
            else:
                result = "other"
        yield dict(scene=name, seed=s, task=t, step=i + 1, gain=pair["gain"], rescore=result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    write(args.output, list(collect(args.folder)))
