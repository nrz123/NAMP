"""逐条回放历史结果。只读快照与工作文件隔离。"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from namp import Config, run_episode
from scenarios.run import GROUPS, STREAMS

DATA = Path(__file__).parent / "reference"


def replay(item):
    group, series = item
    task, _ = GROUPS[group]
    base = DATA / group
    with gzip.open(base / f"{series}.expected.gz") as stream:
        cases = json.load(stream)
    steps = windows = 0
    with TemporaryDirectory() as work:
        for record in cases:
            case = record["case"]
            env = task(case)
            result = run_episode(
                env,
                Path(work) / "state.gz",
                Config(seed=STREAMS[series]),
                source=base / f"{series}.start.gz",
            )
            history = result["windows"]
            decisions = [d for w in history for d in w["steps"]]
            actual = dict(
                training=[result["training"][k]["state_sha256"] for k in ("before", "after")],
                trajectory=[
                    [d["action"][0], *d["state"], d["event"], d["score"]] for d in decisions
                ],
                candidates=[[[a[0], v] for a, v in d["candidates"]] for d in decisions],
                passes=[d["passes"] for d in decisions],
                windows=[
                    [w[k] for k in ("branch_reward", "credits", "c_updates", "close_reason")]
                    for w in history
                ],
                calls=result["calls"],
                precision=result["precision"],
                fractional_queries=getattr(env, "fractional_queries", 0),
            )
            for key, value in actual.items():
                if value != record[key]:
                    raise AssertionError(f"{group}/{series}/{case} differs: {key}")
            steps += result["steps"]
            windows += len(history)
    return dict(group=group, series=series, cases=len(cases), steps=steps, windows=windows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    items = [(g, s) for g in GROUPS for s in STREAMS]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for result in pool.map(replay, items):
            print(json.dumps(result), flush=True)
