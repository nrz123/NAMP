"""从 R130 末态独立复现指定的 R131 实验组。"""

import argparse
from pathlib import Path

from scenarios.run import ARMS, GROUPS, ROOT, STREAMS

from .train import run_stream


def lane(folder, group, series, arm):
    (source,) = (ROOT / "history/R130" / group).glob(f"{series}_*.json.gz")
    *labels, wins, count = run_stream(
        folder, group, series, arm, source, offset=2000, config_arm=arm
    )
    print(*labels, wins, "/", count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    for group in ("low", "regular", "single"):
        for series in STREAMS:
            lane(args.folder, group, series, args.arm)
