"""R188. Frozen hover, all-cell fitting, interpolation, identical cost ceilings."""

import argparse
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments.hover181_warm import preload
from experiments.hover184 import LIMITS, run
from namp.regions import RegionField
from namp.training import _save

CASES = range(188201, 188233)
ENGINES = ("batch", "mapped")
MODES = (*LIMITS, "audit")
ROOT = Path(__file__).resolve().parents[1] / "portability188"


def jobs(folder, cases):
    for c in cases:
        order = MODES if (c // 2) % 2 else MODES[::-1]
        for mode in order:
            reverse = ((c - CASES.start) // 2 + c % 2 + MODES.index(mode)) % 2
            for engine in ENGINES[:: (-1 if reverse else 1)]:
                yield folder, c, mode, engine


def job(spec):
    folder, c, mode, engine = spec
    path = folder / f"{c}_{mode}_{engine}.json.gz"
    if path.exists():
        return
    if mode == "audit":
        # Instrument the first decision outside the CPU-controlled runs.
        latest = RegionField._latest
        count = 0

        def counted(self, point):
            nonlocal count
            count += 1
            return latest(self, point)

        with patch.object(RegionField, "_latest", counted):
            z = run(c, "on_all", mode, engine=engine)
        z["scalar_queries"] = count
    else:
        z = run(c, "on_all", mode, engine=engine)
    z["engine"] = engine
    _save(path, z)
    print(c, mode, engine, len(z.get("records", ())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cases", type=int, nargs="+", default=CASES)
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, jobs(args.folder, args.cases)))
