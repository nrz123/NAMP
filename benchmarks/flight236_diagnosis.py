"""Reproduce the R235 failure diagnosis before evaluating new seeds."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight233_replay import replay
from benchmarks.flight234_summary import write
from benchmarks.flight235 import DESIGNS


def failures(folder):
    for batch in ("initial", "holdout"):
        for scene in ("gust", "gates"):
            cls = DESIGNS[scene][0]
            cases = defaultdict(lambda: defaultdict(list))
            with (folder / f"{batch}_{scene}.csv").open(newline="") as fp:
                for r in csv.DictReader(fp):
                    cases[int(r["seed"]), r["task"]][r["arm"]].append(r)
            assert len(cases) == 24
            for (seed, task), arms in cases.items():
                reference = arms["rolling"]
                planned = arms["R235-T"]
                result, _ = replay(cls, seed, task, "R235-T", planned)
                other, _ = replay(cls, seed, task, "rolling", reference)
                if result == "success":
                    continue
                env = cls(seed, task)
                split = mode = None
                for i, row in enumerate(planned):
                    if split is None and i < len(reference):
                        direct = " ".join(
                            f"{float(z):g}" for z in reference[i]["action"].split()
                        )
                        if row["action"] != direct:
                            split = i + 1
                            mode = next(
                                k
                                for k in ("prefix", "refreshed", "proposed", "tight", "no_hit")
                                if int(row[k])
                            )
                    env.step(tuple(map(float, row["action"].split())))
                delta = env.goal - env.s[:3]
                distance = np.linalg.norm(delta)
                yield dict(
                    batch=batch,
                    scene=scene,
                    seed=seed,
                    task=task,
                    outcome=result,
                    rolling=other,
                    first_different_action=split,
                    mode=mode,
                    full=sum(int(r["full"]) for r in planned),
                    final_distance=round(float(distance), 6),
                    closing_speed=round(float(delta @ env.s[6:9] / distance), 6),
                )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    cases = list(failures(root / "portability235"))
    output = root / "portability236"
    output.mkdir(exist_ok=True)
    write(output / "prior_failures.csv", cases)
