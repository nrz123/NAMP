"""R185. Same starting states and frozen C/PUCT for three chain implementations."""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.hover181_warm import preload
from experiments.hover184 import LIMITS, run
from namp.training import _save

CASES = range(185201, 185233)
ENGINES = ("reference", "matrix", "fast")
ROOT = Path(__file__).resolve().parents[1] / "portability185"
MODES = (*LIMITS, "audit", "full")


def experiments(path, cases, modes, engines=ENGINES):
    for case in cases:
        pair = (case - CASES.start) // 2
        order = list(modes)
        if pair % 2:
            order.reverse()
        for mode in order:
            shift = (pair + MODES.index(mode.removeprefix("all_"))) % len(engines)
            for engine in engines[shift:] + engines[:shift]:
                yield path, case, engine, mode


def job(spec):
    folder, case, engine, mode = spec
    path = folder / f"{case}_{mode}_{engine}.json.gz"
    if path.exists():
        return
    arm = "on_all" if mode == "full" or mode.startswith("all_") else "off_root"
    data = run(
        case, arm, "audit" if mode == "full" else mode.removeprefix("all_"), engine=engine
    )
    data["engine"] = engine
    _save(path, data)
    print(case, mode, engine, len(data.get("records", ())), flush=True)


def cli(cases=CASES, engines=ENGINES, modes=MODES):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cases", nargs="+", type=int, default=cases)
    parser.add_argument("--modes", nargs="+", choices=modes, default=modes)
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(
            pool.imap_unordered(job, experiments(args.folder, args.cases, args.modes, engines))
        )


if __name__ == "__main__":
    cli()
