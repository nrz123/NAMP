"""一次性清空搜索树，原始参数只读。训练与对照使用独立工作目录。"""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from namp.training import _save, _summary
from scenarios.run import GROUPS, ROOT, STREAMS, run_case

COUNTS = {"single": 10, "regular": 6, "low": 4}


def read_state(path):
    with gzip.open(path) as stream:
        return json.load(stream)


def prepare(group, series, folder):
    (source,) = (ROOT / "history/R129" / group).glob(f"{series}_*.json.gz")
    state = read_state(source)
    cleared = {**state, "tree": []}
    target = folder / "start" / group / f"{series}.json.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    _save(target, cleared)
    reset = read_state(target)
    if reset != cleared or reset["weights"] != state["weights"]:
        raise RuntimeError("reset checkpoint changed non-tree fields")
    return _summary(state), _summary(reset)


def train_lane(group, series, arm, folder):
    (source,) = (ROOT / "history/R129" / group).glob(f"{series}_*.json.gz")
    if arm == "reset":
        source = folder / "start" / group / f"{series}.json.gz"
    return run_stream(folder, group, series, arm, source, offset=1000)


def run_stream(folder, group, series, arm, source, *, offset, config_arm=None):
    """R130 与 R131 各自选择档案和参数，共用连续训练及校验流程。"""
    raw = folder / arm / group / series
    raw.mkdir(parents=True, exist_ok=False)
    target = folder / arm / "models" / group / f"{series}.json.gz"
    if target.exists():
        raise FileExistsError(target)
    previous = _summary(read_state(source))
    if config_arm and not (previous["visits"] and previous["c_updates"]):
        raise ValueError("R131 requires both trained C and PUCT")
    first = GROUPS[group][1] + offset + list(STREAMS).index(series) * 100
    successes = 0
    for case in range(first, first + COUNTS[group]):
        start = perf_counter()
        # R130、R131 历史对照固定使用当时的采样分布。日常续训走 scenarios.run。
        row = run_case(
            group,
            series,
            case,
            target,
            source,
            config_arm,
            gaussian_sigma=1 / 6,
            paired_feedback=False,
        )
        if config_arm:
            row["elapsed"] = perf_counter() - start
        metrics = row["metrics"]
        if (
            metrics["direction_searches"] != row["steps"]
            or metrics["complete_iterations"] != 3 * row["steps"]
        ):
            raise RuntimeError("unexpected planning schedule")
        training = row["training"]
        if not training["loaded"] or previous != training["before"]:
            raise RuntimeError("learner continuity failed")
        previous = training["after"]
        successes += row["status"] == 1
        (raw / f"{case}.json").write_text(
            json.dumps(row, separators=(",", ":")), encoding="utf-8"
        )
    if previous != _summary(read_state(target)):
        raise RuntimeError("final state verification failed")
    return arm, group, series, successes, COUNTS[group]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=9)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    lanes = [(g, s) for g in GROUPS for s in STREAMS]
    checks = []
    for group, series in lanes:
        old, reset = prepare(group, series, args.folder)
        checks.append(dict(group=group, series=series, original=old, reset=reset))
    (args.folder / "reset.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print("9 lanes verified before training", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(train_lane, g, s, arm, args.folder)
            for arm in ("reset", "control")
            for g, s in lanes
        ]
        for future in as_completed(futures):
            print(*future.result(), flush=True)


if __name__ == "__main__":
    main()
