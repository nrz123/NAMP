"""R136 无人机根动作覆盖实验。沿用 R135 末态，训练和冻结评测使用相同参数。"""

import argparse
from dataclasses import replace
from pathlib import Path

from experiments.deeper import COUNT, DEEP, FIRST, RESULT, run

SOURCE = RESULT.parent / "navigation135"
START = FIRST + COUNT
BATCH = 8
COVER = replace(DEEP, root_extra_iterations=10, independent_interp=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--first", type=int)
    parser.add_argument("--count", type=int, default=BATCH)
    args = parser.parse_args()
    if args.source and args.first is None:
        parser.error("--source requires --first")
    run(
        args.output,
        args.source or SOURCE,
        START if args.first is None else args.first,
        args.count,
        COVER,
    )
