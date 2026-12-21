"""只预加载运行库。控制器、初态、动力学和冻结参数仍由独立进程创建。"""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.hover181 import ARMS, CASES, CFG, run
from namp.attention import AttentionPriorC
from namp.training import _save


def preload():
    AttentionPriorC(12, CFG.c_window, CFG.seed)


def job(spec):
    folder, c, arm = spec
    path = folder / f"{c}_warm_{arm}.json.gz"
    if path.exists():
        return
    z = run(c, arm, "cpu")
    z["mode"] = "warm"
    _save(path, z)
    print(c, arm, len(z["records"]), z["records"][-1]["stop"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    preload()
    jobs = [
        (args.folder, c, ARMS[(i + c) % len(ARMS)]) for c in CASES for i in range(len(ARMS))
    ]
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, jobs))
