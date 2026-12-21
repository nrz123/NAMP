"""追加调用上限敏感性检查。验证原始前缀，只保留新后缀。"""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.hover180 import CAP, TEST, read
from experiments.hover180_run import run
from namp.training import _digest, _save


def stable(r):
    return {k: v for k, v in r.items() if k not in ("cpu", "wall")}


def job(spec):
    folder, c, arm = spec
    dest = folder / f"{c}_{arm}8.json.gz"
    if dest.exists():
        return
    old = read(folder / f"{c}_{arm}.json.gz")
    if old["abort"] is None:
        return
    new = run(c, arm, cap=2 * CAP)
    n = len(old["steps"])
    assert _digest(list(map(stable, old["steps"]))) == _digest(
        list(map(stable, new["steps"][:n]))
    )
    assert new["source"] == old["source"]
    new["steps"] = new["steps"][n:]
    _save(dest, new)
    print(c, arm, n, len(new["steps"]), bool(new["abort"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(
            pool.imap_unordered(job, [(args.folder, c, a) for c in TEST for a in ("a", "fine")])
        )
