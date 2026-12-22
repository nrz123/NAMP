"""R210 common-state frozen test and post-training paired closed-loop simulation."""

import argparse
from pathlib import Path

from experiments import flight210
from experiments.flight209_run import run
from experiments.hover181_warm import preload

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument(
        "--frozen", action="store_true", help="use identical R209 bounded snapshots"
    )
    ap.add_argument("--groups", nargs="+", choices=flight210.GROUPS, default=flight210.GROUPS)
    a = ap.parse_args()
    preload()
    run(a.folder, a.workers, groups=a.groups, frozen=a.frozen, study=flight210)
