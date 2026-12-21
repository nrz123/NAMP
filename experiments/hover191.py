"""Fresh paired direct flights with weighted and fitted controls."""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.hover181_warm import preload
from experiments.hover184 import LIMITS, run
from namp import ActionBlend
from namp.training import _save

CASES = range(191201, 191233)
ROOT = Path(__file__).resolve().parents[1] / "portability191"
BLEND = ActionBlend()
ARMS = {"legacy_fit": "off_all", "weighted": "off_weighted"}
MODES = (*LIMITS, "audit")


def jobs(folder):
    for c in CASES:
        pair = (c - CASES.start) // 2
        for mode in MODES[:: (-1 if pair % 2 else 1)]:
            reverse = (pair + c % 2 + MODES.index(mode)) % 2
            for name in tuple(ARMS)[:: (-1 if reverse else 1)]:
                yield folder, c, mode, name


def job(spec):
    folder, c, mode, name = spec
    path = folder / f"{c}_{mode}_{name}.json.gz"
    if path.exists():
        return
    control = BLEND if name == "weighted" else "legacy_fit"
    z = run(c, ARMS[name], mode, engine="direct", control=control)
    z["rule"] = name
    _save(path, z)
    print(c, mode, name, len(z.get("records", ())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, jobs(args.folder)))
