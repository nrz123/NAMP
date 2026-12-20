"""R162。确定训练轮次后冻结控制器，验证与最终测试不写回，不选最佳轮次。"""

import argparse
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.diverse import _save
from experiments.endurance import CFG, GROUPS, PHASES, TASKS, TEST, VALID, initial
from experiments.input_grid import TASK_ORDER
from experiments.reliable import evaluate
from experiments.reliable_probes import compare
from experiments.timing_trials import times
from namp.planner import Planner
from namp.training import training_session

PROBES = range(162801, 162809)
FINAL = ("initial", "r32", "original32", "matched")
VALID_PHASES = PHASES[:5]


def design(t, c):
    """每项任务八例。时刻、迭代轮次、提供前缀的流各有两种，完全交叉。"""
    i = c - PROBES.start
    step = times(t)[i // 4]
    seed = 1628000 + 100 * TASK_ORDER.index(t) + 3 * i
    return "ab"[i % 2], step, 1 + (i // 2) % 2, [seed, seed + 1, seed + 2]


def probe(t, c):
    g, step, iteration, seeds = design(t, c)
    planner = Planner(TASKS[t][0](c), CFG)
    with (
        TemporaryDirectory() as tmp,
        training_session(planner, Path(tmp) / "eval.gz", source=initial(t, g)) as (info, _),
    ):
        planner.branch += 1
        sha = info["before"]["state_sha256"]
        return compare(t, c, planner, sha, g, step, iteration, seeds)


def jobs(folder, mode):
    if mode == "probe":
        for c in PROBES:
            for t in TASK_ORDER:
                yield folder, t, None, "probe", c
        return
    cases, phases = (VALID, VALID_PHASES) if mode == "valid" else (TEST, FINAL)
    for phase in phases:
        for c in cases:
            for t, g in GROUPS:
                yield folder, t, g, phase, c


def output(spec):
    folder, t, g, phase, c = spec
    return folder / "evaluation" / f"{phase}_{g}_{t}_{c}.json.gz"


def job(spec):
    folder, t, g, phase, c = spec
    target = output(spec)
    if not target.exists():
        r = probe(t, c) if g is None else evaluate(*spec)
        _save(target, r)
        print(phase, t, g, c, flush=True)


def run(folder, mode, workers):
    (folder / "evaluation").mkdir(exist_ok=True)
    with get_context("spawn").Pool(workers) as pool:
        list(pool.imap_unordered(job, jobs(folder, mode)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("mode", choices=["valid", "test", "probe"])
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    run(args.folder, args.mode, args.workers)
