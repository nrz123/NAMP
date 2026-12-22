"""R201. Stop before choosing another scale once enough distinct positives were seen."""

import argparse
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments import flight199, flight200
from experiments.flight197 import Limited, Training, setup
from experiments.hover181_warm import preload
from namp import search

ROOT = Path(__file__).resolve().parents[1] / "portability201"
TRAIN = {"a": range(201001, 201073, 2), "b": range(201002, 201074, 2)}
TEST = range(201201, 201265)
LIMITS = {"fixed": None, "k1": 1, "k2": 2, "k3": 3}
ARMS = (*LIMITS, "fine")


def source(group):
    return flight200.ROOT / "center" / group / "learned.json.gz"


def canonical(token, ids):
    # Physical hits use an integer pointing to a fine-grid coordinate. A regional
    # hit already carries its center in the same integer chart. Merge aliases.
    if isinstance(token, tuple):
        kind, point = token
        assert kind == "region"
        return ids.get(point, token)
    return token


@contextmanager
def stopping(mode):
    """Only alter the decision to request a NEW scale. Each fine chain starts afresh.

    Use a process-local experiment adapter so all existing checkpoints, planners
    and R200 replays keep their defaults. Each worker plans synchronously.
    """
    if mode == "fine" or LIMITS[mode] is None:
        yield
        return
    target = LIMITS[mode]
    choose = search.choose_direction
    seen = set()

    def gated(p, g, chain):
        if g.source_exp is None:
            seen.clear()
        seen.update(canonical(a, p.anchor_ids) for a in chain["anchors"])
        if len(seen) >= target:
            p.metrics["anchor_stops"] += 1
            if g.source_exp is None:
                p.metrics["fine_stops"] += 1
            return None
        return choose(p, g, chain)

    with patch.object(search, "choose_direction", gated):
        yield


def make(e: Limited, mode, training=False):
    assert mode in LIMITS and training
    return setup(e, Training)


def train(job):
    root, mode, group = job
    with patch.multiple(flight199, TRAIN=TRAIN, source=source, make=make), stopping(mode):
        # The apart sampler wraps the gate and only labels real PUCT choices.
        flight199.train((root, mode, group))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    preload()
    with get_context("fork").Pool(args.workers) as pool:
        pool.map(train, [(args.folder, m, g) for m in LIMITS for g in TRAIN])
