"""R182 固定初始格长的尺度配对。复用 R181 限额执行与 R180 冻结存档。"""

import argparse
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments import hover181 as trial
from experiments import hover181_trace as trace
from experiments.hover181_warm import preload
from namp.coordinates import FineFrame
from namp.diffusion import ForwardChain
from namp.training import _save

ROOT = Path(__file__).resolve().parents[1] / "portability182"
CASES = range(182101, 182165)
CORE = CASES[:32]
LIMITS = {"main": 1.5, "long": 3.0}
GRIDS = ("base", "wide", "auto")
original_setup = trial.setup


def arms(c):
    return [
        f"{grid}_{scale}"
        for grid in (GRIDS if c in CORE else ("auto",))
        for scale in ("full", "fine")
    ]


def setup(e, arm):
    grid, scale = arm.split("_")
    assert grid in GRIDS and scale in ("fine", "full")
    p, meta = original_setup(e, grid if scale == "full" else "fine")
    if scale == "fine" and grid != "base":
        # 与完整组使用同一格长数据。在首个连续状态注册之前设置。
        f = FineFrame(trial.width(grid, meta["h"], meta["H"]), meta["origin"])
        p.boundary.frame = f
        meta["used"] = f.h
    return p, meta


@contextmanager
def meter():
    advance = ForwardChain.advance
    decide = trial.decide
    audit = []
    current = None

    def charge(chain, graph, selected, admit=None):
        k = 0 if graph.source_exp is None else 2
        n = len(chain.mass)
        edges = sum(len(graph.rows[i][selected[i]].prob) for i in chain.mass)
        value = advance(chain, graph, selected, admit)
        current[k] += n
        current[k + 1] += edges
        return value

    def measure(*args):
        nonlocal current
        current = [0, 0, 0, 0]
        audit.append(current)
        return decide(*args)

    with patch.object(ForwardChain, "advance", charge), patch.object(trial, "decide", measure):
        yield audit


def run(c, arm, mode):
    if mode == "trace":
        with patch.object(trace, "setup", setup):
            return trace.trace(c, arm)
    # 每个任务独立进程。作用域仅覆盖一次评测，核心源码保持不变。
    with (
        patch.object(trial, "setup", setup),
        patch.object(trial, "LIMIT", LIMITS[mode]),
        meter() as audit,
    ):
        data = trial.run(c, arm, "cpu")
    data["mode"] = mode
    data["limit"] = LIMITS[mode]
    for r, work in zip(data["records"], audit, strict=True):
        r["work"] = work
    return data


def job(spec):
    folder, c, arm, mode = spec
    path = folder / f"{c}_{mode}_{arm}.json.gz"
    if path.exists():
        return
    data = run(c, arm, mode)
    _save(path, data)
    if mode == "trace":
        print(c, mode, arm, data["paid"], flush=True)
    else:
        rs = data["records"]
        print(
            c,
            mode,
            arm,
            len(rs),
            rs[-1]["stop"] or ("exit" if rs[-1]["reward"] < 0 else "ok"),
            flush=True,
        )


def specs(folder, cases, modes):
    for mode in modes:
        for c in cases:
            group = arms(c) + ([] if mode == "trace" else ["cem"])
            # 在两个流内轮换先后，减少顺序与负载的混杂。
            shift = ((c - CASES.start) // 2 + list((*LIMITS, "trace")).index(mode)) % len(group)
            for a in group[shift:] + group[:shift]:
                yield folder, c, a, mode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cases", nargs="+", type=int, default=CASES)
    parser.add_argument(
        "--modes", nargs="+", choices=[*LIMITS, "trace"], default=["main", "trace", "long"]
    )
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, specs(args.folder, args.cases, args.modes)))
