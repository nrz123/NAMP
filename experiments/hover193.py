"""Matched R192 and fresh flights, changing only deterministic computation reuse."""

import argparse
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments import hover184 as runner
from experiments.hover181_warm import preload
from experiments.hover191 import BLEND
from experiments.hover192 import CASES as HISTORICAL
from namp.training import _save

ROOT = Path(__file__).resolve().parents[1] / "portability193"
FRESH = range(193201, 193265)
CASES = (*HISTORICAL, *FRESH)
ARMS = ("original", "reuse")
COUNTERS = (
    "coarse_prefix_reused",
    "coarse_suffix_expanded",
    "prior_reused",
    "candidate_block_hits",
    "projected_rows_reused",
    "abstract_rows_built",
)


def run(c, arm):
    assert arm in ARMS
    describe = runner.describe
    last = dict.fromkeys(COUNTERS, 0)

    def details(p, d):
        # Called after the clock stops. The decision digest also covers all
        # passes, candidate identities and the final control verification.
        result = describe(p, d)
        result["q"] = [q for _, q in d.candidates]
        result["trace"] = {k: p.metrics[k] - last[k] for k in COUNTERS}
        last.update({k: p.metrics[k] for k in COUNTERS})
        return result

    with patch.object(runner, "describe", details):
        z = runner.run(
            c, "off_weighted", "main", engine="direct", control=BLEND, reuse=arm == "reuse"
        )
    z["arm"] = arm
    return z


def job(spec):
    folder, c, arm = spec
    data = run(c, arm)
    _save(folder / f"{c}_{arm}.json.gz", data)
    records = data["records"]
    print(c, arm, len(records), records[-1]["stop"], flush=True)


def jobs(folder):
    for i, c in enumerate(CASES):
        # Balance submission order within both alternating checkpoint streams.
        for arm in ARMS[:: (-1 if (i // 2 + i) % 2 else 1)]:
            yield folder, c, arm


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, jobs(args.folder)))
