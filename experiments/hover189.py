"""Fresh paired flights: R188 mapped vs physical arrivals without cell sampling."""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.hover181_warm import preload
from experiments.hover184 import LIMITS, run
from experiments.hover188 import CASES as PREVIOUS
from namp.training import _save

CASES = range(189201, 189233)
ARMS = {"mapped": "on_all", "direct": "off_all"}
MODES = (*LIMITS, "audit")
ROOT = Path(__file__).resolve().parents[1] / "portability189"


def jobs(folder, repeat=False):
    if repeat:
        for c in PREVIOUS:
            for mode in ("long", "audit"):
                yield folder, c, mode, "direct"
        return
    for c in CASES:
        pair = (c - CASES.start) // 2
        for mode in MODES[:: (-1 if pair % 2 else 1)]:
            reverse = (pair + c % 2 + MODES.index(mode)) % 2
            for engine in tuple(ARMS)[:: (-1 if reverse else 1)]:
                yield folder, c, mode, engine


def job(spec):
    folder, c, mode, engine = spec
    path = folder / f"{c}_{mode}_{engine}.json.gz"
    if path.exists():
        return
    z = run(
        c,
        ARMS[engine],
        mode,
        engine=engine,
        control="legacy_fit" if engine == "direct" else None,
    )
    z["engine"] = engine
    _save(path, z)
    print(c, mode, engine, len(z.get("records", ())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument(
        "--repeat188",
        action="store_true",
        help="Repeat the previous 32 starts with direct dynamics",
    )
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, jobs(args.folder, args.repeat188)))
