"""配对运行。仅细尺度对照每例读取完整方法的同一份起点，不回写训练流。"""

import argparse
import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from namp import FixedConfig as Config
from namp import run_episode
from scenarios.navigation import DroneGates, Inertia2D

# R132 至 R134 的历史对照留用当时的过门评分。
TASKS = {"plane": Inertia2D, "drone": partial(DroneGates, gate_anchor_peak=0.0)}
ARCHIVE = Path(__file__).resolve().parents[1] / "navigation132"


def run(task, case, arm, folder, checkpoint, source=None, initialize=False):
    env = TASKS[task](case)
    start = env.s.tolist()
    config = Config(
        paired_feedback=False, max_scales=1 if arm == "fine" else 3, verify_unknown=True
    )
    t = perf_counter()
    result = run_episode(env, checkpoint, config, source=source, initialize=initialize)
    elapsed = perf_counter() - t
    outcome = env.outcome(env.s)
    if outcome == "running":
        outcome = "timeout"
    result.update(task=task, arm=arm, case=case, start=start, outcome=outcome, seconds=elapsed)
    print(task, case, arm, outcome, env.steps, round(elapsed, 2), flush=True)
    (folder / f"{task}_{case}_{arm}.json").write_text(json.dumps(result), encoding="utf8")
    return result


def experiment(folder, first, count, fresh, origin_dir=ARCHIVE):
    folder.mkdir(parents=True, exist_ok=False)
    for task in TASKS:
        checkpoint = folder / f"{task}.json.gz"
        if fresh:
            # 新任务仅在预热回合初始化一次，另存预热末态作为正式评测起点。
            run(task, first - 1, "warmup", folder, checkpoint, initialize=True)
            source = folder / f"{task}_start.json.gz"
            source.write_bytes(checkpoint.read_bytes())
        else:
            source = origin_dir / f"{task}.json.gz"
        for case in range(first, first + count):
            with TemporaryDirectory() as tmp:
                origin = checkpoint if checkpoint.exists() else source
                fine = run(task, case, "fine", folder, Path(tmp) / "fine.gz", source=origin)
            full = run(task, case, "full", folder, checkpoint, source=source)
            if fine["training"]["before"] != full["training"]["before"]:
                raise RuntimeError("different training states at paired start")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", action="store_true", help="在新目录复现首次实验")
    parser.add_argument("--source", type=Path, help="从上批输出目录的两份存档续训")
    parser.add_argument("--first", type=int)
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()
    if args.count < 1 or (args.first is not None and args.first < 1):
        parser.error("count and first must be positive")
    if args.source and (args.replay or args.first is None):
        parser.error("use --source with --first and without --replay")
    first = args.first if args.first is not None else (132001 if args.replay else 132009)
    experiment(args.output, first, args.count, args.replay, args.source or ARCHIVE)
