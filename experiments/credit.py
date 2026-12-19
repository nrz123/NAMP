"""R137 接续 R136 的无人机 C 与 PUCT，分离成对训练和冻结评测。"""

import argparse
from dataclasses import replace
from pathlib import Path

from experiments.deeper import run
from experiments.root_coverage import COVER, SOURCE

PAIRED = replace(COVER, paired_feedback=True)
ORIGIN = SOURCE.parent / "navigation136"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, default=ORIGIN)
    parser.add_argument("--first", type=int, default=132121)
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()
    run(args.output, args.source, args.first, args.count, PAIRED)
