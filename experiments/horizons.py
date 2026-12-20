"""R149 四组长时域仿真。沿用 R147 的全套规划参数和 R148 的训练末态。"""

import argparse
from pathlib import Path

from experiments.diverse import ARCHIVE as PREVIOUS
from experiments.diverse import TASKS as OLD
from experiments.diverse import migrate, run
from scenarios.horizons import Following, Heat, Production, Reserve

ARCHIVE = PREVIOUS.parent / "portability149"
TASKS = dict(
    production=(Production, "inventory"),
    reserve=(Reserve, "battery"),
    heat=(Heat, "climate"),
    following=(Following, "climate"),
)
TRAIN = range(149001, 149007)
TEST = range(149101, 149121)


def donor(task):
    return PREVIOUS / TASKS[task][1] / "learner.json.gz"


def transfer(task):
    make, old = TASKS[task]
    return migrate(donor(task), OLD[old][0](148005), make(TRAIN.start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.folder, args.workers, TASKS, TRAIN, TEST, transfer)
