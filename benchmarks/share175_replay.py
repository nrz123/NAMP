"""独立用 R167、R173、R174 原入口每四个种子取一个复跑 A、B、C。另对首种子 D、E、F 禁用复用重跑。"""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.arrival_audit import run as arrival
from experiments.budget174 import run as equal
from experiments.gate173 import run as previous
from experiments.share175 import ARCHIVE, NEW, base, run
from namp.training import _digest, _save

from .reselect_replay import NoMemo


def job(spec):
    g, c, a, folder = spec
    path = folder / f"{g}_{c}_{a}.json.gz" if folder else None
    if path and path.exists():
        return
    if a in "ABC":
        r = arrival(g, c, "C") if a == "A" else (previous if a == "B" else equal)(g, c, "C", {})
        assert not r.get("stopped")
        result = {k: r[k] for k in ("case", "stream", "arm", "source", "steps", "calls")}
        result["arm"] = a
    else:
        result = run(g, c, a, NoMemo())
    if path:
        _save(path, result)
    else:
        chunk = base.read(ARCHIVE / f"batch_{(c - NEW.start) // 2:02}.json.gz")
        x = next(r for r in chunk if (r["case"], r["stream"], r["arm"]) == (c, g, a))
        assert _digest({k: x[k] for k in result}) == _digest(result)
    print(g, c, a, flush=True)


def specs(folder):
    return [
        (g, c, a, folder)
        for c in NEW[::4]
        for g in "ab"
        for a in ("ABCDEF" if c == NEW.start else "ABC")
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.save:
        args.save.mkdir(exist_ok=True, parents=True)
    with get_context("spawn").Pool(args.workers) as pool:
        list(pool.imap_unordered(job, specs(args.save)))
