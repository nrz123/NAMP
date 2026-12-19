"""逐条回放历史结果。只读快照与工作文件隔离。"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.checkpoint import align_legacy_windows, compare_final
from namp import Config, run_episode
from scenarios.run import GROUPS, ROOT, STREAMS

DATA = Path(__file__).parent / "reference"


def replay(item, *, strict_digest=False):
    group, series = item
    task, _ = GROUPS[group]
    base = DATA / group
    with gzip.open(base / f"{series}.expected.gz") as stream:
        cases = json.load(stream)
    steps = windows = 0
    previous = cases[0]["training"][0]
    with TemporaryDirectory() as work:
        target = Path(work) / "state.gz"
        for record in cases:
            case = record["case"]
            env = task(case)
            result = run_episode(
                env,
                target,
                Config(paired_feedback=False, seed=STREAMS[series], gaussian_sigma=1 / 6),
                source=base / f"{series}.start.gz",
            )
            training = result["training"]
            if not training["loaded"] or training["before"]["state_sha256"] != previous:
                raise AssertionError(f"{case} lost the previous training state")
            previous = training["after"]["state_sha256"]
            if strict_digest and previous != record["training"][1]:
                raise AssertionError(f"{case} differs from the historical digest")
            history = result["windows"]
            align_legacy_windows(history)
            decisions = [d for w in history for d in w["steps"]]
            actual = dict(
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
        (archive,) = (ROOT / "history/R129" / group).glob(f"{series}_*.json.gz")
        error = compare_final(target, archive, previous, cases[-1]["training"][-1])
    return dict(
        group=group,
        series=series,
        cases=len(cases),
        steps=steps,
        windows=windows,
        max_error=error,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--strict-digest", action="store_true")
    args = parser.parse_args()
    items = [(g, s) for g in GROUPS for s in STREAMS]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for result in pool.map(partial(replay, strict_digest=args.strict_digest), items):
            print(json.dumps(result), flush=True)
