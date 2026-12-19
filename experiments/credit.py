"""接续已有无人机 C 与 PUCT，分离成对训练和冻结评测。"""

import argparse
from dataclasses import replace
from pathlib import Path

from experiments.deeper import run
from experiments.root_coverage import COVER, SOURCE
from scenarios.navigation import DroneGates

PAIRED = replace(COVER, paired_feedback=True)
ORIGIN = SOURCE.parent / "navigation136"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=ORIGIN)
    parser.add_argument("--first", type=int, default=132121)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument(
        "--gate-anchor-peak",
        type=float,
        default=DroneGates.DEFAULT_GATE_PEAK,
        help="门中心即时奖励，设为 0 复现 R137",
    )
    args = parser.parse_args()
    run(
        args.output,
        args.source,
        args.first,
        args.count,
        PAIRED,
        gate_anchor_peak=args.gate_anchor_peak,
    )
