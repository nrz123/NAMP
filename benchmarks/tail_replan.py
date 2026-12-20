"""用 R167 原采集入口独立重跑新样本，剥离 R170 的价值跟踪。"""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.arrival_audit import run
from experiments.inheritance_audit import read
from namp.training import _digest, _save

NEW = range(170101, 170133)
ARCHIVE = Path(__file__).resolve().parents[1] / "portability170"


def job(spec):
    g, c, a, folder = spec
    path = folder / f"{g}_{c}_{a}.json.gz" if folder else None
    if path and path.exists():
        return
    old = run(g, c, "C")
    assert not old["stopped"]
    result = {k: old[k] for k in ("case", "stream", "arm", "source", "steps", "calls")}
    result["arm"] = a
    if path:
        _save(path, result)
    else:
        chunk = read(ARCHIVE / f"batch_{(c - 170101) // 2:02}.json.gz")
        x = next(r for r in chunk if (r["case"], r["stream"], r["arm"]) == (c, g, a))
        assert _digest({k: x[k] for k in result}) == _digest(result)
    print(g, c, a, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.save:
        args.save.mkdir(exist_ok=True, parents=True)
    with get_context("spawn").Pool(args.workers) as pool:
        list(
            pool.imap_unordered(
                job, [(g, c, a, args.save) for c in NEW for g in "ab" for a in ("A",)]
            )
        )
