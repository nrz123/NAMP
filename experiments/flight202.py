"""R202. Stop coarse expansion using only information already available in this decision."""

import argparse
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments import flight199, flight201
from experiments.flight197 import Training, setup
from experiments.hover181_warm import preload
from namp import RegionPlanner, search

ROOT = Path(__file__).resolve().parents[1] / "portability202"
TRAIN = {"a": range(202001, 202073, 2), "b": range(202002, 202074, 2)}
TEST = range(202201, 202265)
MODES = ("fixed", "k1", "consecutive", "distinct2", "distinct3")
PRE = (*MODES, "fine_first", "fine")
POST = tuple("trained_" + m for m in MODES)
ALL = PRE + POST


def source(group):
    # One common pair of inherited streams. Separate destinations for each arm.
    return flight201.ROOT / "fixed" / group / "learned.json.gz"


class History:
    """Evidence from fine chains built at a single physical decision."""

    def __init__(self, mode):
        self.mode = mode
        self.streak = 0
        self.seen = set()

    def update(self, points):
        self.streak = self.streak + 1 if points else 0
        self.seen.update(points)
        if self.mode == "consecutive":
            return self.streak >= 2
        if self.mode == "fine_first":
            return bool(points)
        return len(self.seen) >= {"distinct2": 2, "distinct3": 3}[self.mode]


def points(p, tokens):
    # Physical IDs and regional centers share the same finest integer chart.
    coords = {token[1] for token in tokens if isinstance(token, tuple)}
    ids = {token for token in tokens if not isinstance(token, tuple)}
    if ids:
        physical = {coord for coord, idx in p.anchor_ids.items() if idx in ids}
        assert len(physical) == len(ids)
        coords.update(physical)
    return coords


@contextmanager
def stopping(mode):
    assert mode in PRE
    if mode in ("fixed", "k1", "fine"):
        with flight201.stopping(mode):
            yield
        return
    plan = RegionPlanner.plan
    direction = search.choose_direction

    def reset(p, *, alternative_level=None):
        # Start afresh for every main, alternative and retest planning call.
        p.current_evidence = History(mode)
        try:
            return plan(p, alternative_level=alternative_level)
        finally:
            del p.current_evidence

    def gate(p, g, chain):
        if g.source_exp is None and p.current_evidence.update(points(p, chain["anchors"])):
            p.metrics["anchor_stops"] += 1
            p.metrics["fine_stops"] += 1
            return None
        return direction(p, g, chain)

    with (
        patch.object(RegionPlanner, "plan", reset),
        patch.object(search, "choose_direction", gate),
    ):
        yield


def make(e, mode, training=False):
    assert training and mode in MODES
    return setup(e, Training)


def train(job):
    root, mode, group = job
    with patch.multiple(flight199, TRAIN=TRAIN, source=source, make=make), stopping(mode):
        flight199.train((root, mode, group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    preload()
    jobs = [
        (args.folder, m, g)
        for m in ("fixed", "distinct3", "distinct2", "consecutive", "k1")
        for g in TRAIN
    ]
    with get_context("fork").Pool(args.workers) as pool:
        pool.map(train, jobs)
