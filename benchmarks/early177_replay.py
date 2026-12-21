"""从先前入口复跑 A、B、0，首种子另禁用缓存复跑 1–4 与 S。"""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.arrival_audit import run as arrival
from experiments.early177 import ARCHIVE, NEW, base, run
from experiments.repair176 import run as previous
from namp.training import _digest, _save

from .reselect_replay import NoMemo


def job(spec):
    g, c, a, folder = spec
    path = folder / f"{g}_{c}_{a}.json.gz" if folder else None
    if path and path.exists():
        return
    if a in "AB0":
        r = arrival(g, c, "C") if a == "A" else previous(g, c, "B" if a == "B" else "E", {})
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
        for c in NEW[::8]
        for g in "ab"
        for a in ("AB01234S" if c == NEW.start else "AB0")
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
