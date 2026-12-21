"""R200. Continue R199 center checkpoints with the same trajectory feedback."""

import argparse
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments import flight199
from experiments.hover181_warm import preload

ROOT = Path(__file__).resolve().parents[1] / "portability200"
TRAIN = {"a": range(200001, 200073, 2), "b": range(200002, 200074, 2)}
TEST = range(200201, 200265)


def source(group):
    return flight199.ROOT / "center" / group / "learned.json.gz"


def train(job):
    folder, group = job
    with patch.multiple(flight199, TRAIN=TRAIN, source=source):
        flight199.train((folder, "center", group))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    preload()
    with get_context("fork").Pool(2) as pool:
        pool.map(train, [(args.folder, group) for group in TRAIN])
