"""独立用 R167 C、R170 D 入口复跑新样本 A、B，核查动作、搜索、预算和回报。"""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.arrival_audit import run
from experiments.reselect import ARCHIVE, NEW, base
from experiments.reselect import run as reselect_run
from namp.training import _digest, _save


class NoMemo(dict):
    """每个分支重新计算，包括相同的预测状态。"""

    def __contains__(self, key):
        return False


def check_cache(spec):
    g, c, a = spec
    r = reselect_run(g, c, a, NoMemo())
    chunk = base.read(ARCHIVE / f"batch_{(c - NEW.start) // 2:02}.json.gz")
    z = next(v for v in chunk if (v["stream"], v["case"], v["arm"]) == spec)
    assert _digest(r) == _digest(z)
    print(g, c, a, "ok", flush=True)


def job(spec):
    g, c, a, folder = spec
    path = folder / f"{g}_{c}_{a}.json.gz" if folder else None
    if path and path.exists():
        return
    old = run(g, c, "C") if a == "A" else base.run(g, c, "D")
    assert not old.get("stopped")
    result = {k: old[k] for k in ("case", "stream", "arm", "source", "steps", "calls")}
    result["arm"] = a
    if path:
        _save(path, result)
    else:
        chunk = base.read(ARCHIVE / f"batch_{(c - NEW.start) // 2:02}.json.gz")
        x = next(r for r in chunk if (r["case"], r["stream"], r["arm"]) == (c, g, a))
        assert _digest({k: x[k] for k in result}) == _digest(result)
    print(g, c, a, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--check-cache", action="store_true", help="对首个种子的 C、D 双流逐次重算"
    )
    args = parser.parse_args()
    if args.save:
        args.save.mkdir(exist_ok=True, parents=True)
    with get_context("spawn").Pool(args.workers) as pool:
        if args.check_cache:
            list(
                pool.imap_unordered(
                    check_cache, [(g, NEW.start, a) for g in "ab" for a in "CD"]
                )
            )
            raise SystemExit(0)
        list(
            pool.imap_unordered(
                job, [(g, c, a, args.save) for c in NEW for g in "ab" for a in "AB"]
            )
        )
