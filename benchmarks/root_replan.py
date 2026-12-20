"""独立重跑新种子的完整主控制器，不挂载审计观察器。"""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.reliable import evaluate
from experiments.return_trace import PRIOR
from experiments.root_audit import ARCHIVE, NEW, read, target
from namp.training import _digest


def check(spec):
    folder, g, c = spec
    plain = evaluate(PRIOR, "buffer", g, "r32", c)
    assert _digest(plain) == _digest(read(target(folder, g, c))["main"]), (g, c)
    print(g, c, len(plain["steps"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with get_context("spawn").Pool(args.workers) as pool:
        list(pool.imap_unordered(check, [(args.folder, g, c) for c in NEW for g in "ab"]))
