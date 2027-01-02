"""Evaluate changed feedback choices under fresh, paired winds after selection."""

import argparse
import json
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight239_wind import DRAWS, replay_route
from benchmarks.flight240 import COLUMNS
from benchmarks.flight240_summary import WIND_PAIRS, action, read
from namp.deadline import Departure
from namp.route_feedback import Feedback


def probe(env, row):
    plan = json.loads(row["policy"])
    f = Departure(*plan) if len(plan) == 6 else Feedback(*plan)
    return replay_route(env, action(row), f)[0]


def switches(groups):
    designs = dict(courses())
    for key in sorted({k[:3] for k in groups}):
        scene, seed, task = key
        for a, b in WIND_PAIRS:
            left, right = groups[(*key, a)], groups[(*key, b)]
            for i, (x, y) in enumerate(zip(left, right)):
                if x["cut"] or y["cut"]:
                    break
                if x["policy"] == y["policy"] and action(x) == action(y):
                    continue
                w = read(y)["wind"]
                assert w["choice"] and w["roots"][0] == action(x)
                rec = dict(
                    scene=scene,
                    seed=seed,
                    task=task,
                    reference=a,
                    comparison=b,
                    step=i + 1,
                    original_wins=w["wins"][0],
                    chosen_wins=w["wins"][w["choice"]],
                    old_closed=left[-1]["event"],
                    new_closed=right[-1]["event"],
                    draws=0,
                    old_wins="",
                    new_wins="",
                    rescued="",
                    lost="",
                    old_real="",
                    new_real="",
                )
                if x["policy"] and y["policy"]:
                    env = designs[scene](seed, task)
                    for r in left[:i]:
                        env.step(action(r))
                    one, two = probe(env, x), probe(env, y)
                    old, new = one[2:] == 1, two[2:] == 1
                    rec.update(
                        draws=DRAWS,
                        old_wins=int(old.sum()),
                        new_wins=int(new.sum()),
                        rescued=int((new & ~old).sum()),
                        lost=int((old & ~new).sum()),
                        old_real=int(one[1]),
                        new_real=int(two[1]),
                    )
                yield rec
                break


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    write(args.output, list(switches(trials(args.paths, COLUMNS))))
