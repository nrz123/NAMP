"""R222 conditional transport and conditional fine admission, from R221 fresh/split."""

import os
from pathlib import Path

from experiments import flight216, flight217, flight221
from experiments.flight_training import FlightStudy
from namp.conditional import GroupCoarse, GroupFine
from scenarios.flight221 import SplitUpdates

ROOT = Path(os.environ.get("NAMP_R222", "../r222"))
TEST = range(222201, 222217)
ARMS = ("split", "exact", "limited")


class GroupUpdates(SplitUpdates):
    model_type = GroupFine
    coarse_model_type = GroupCoarse

    def model(self, planner, *args, **kwargs):
        graph = super().model(planner, *args, **kwargs)
        graph.group_stats = planner.metrics
        graph.limited = planner.arm == "limited"
        return graph


def config(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return flight221.config("split")


def flags(arm):
    return dict(
        **flight221.flags("split"),
        grouped=arm != "split",
        per_xv=1 if arm == "limited" else None,
    )


def make(seed, task, arm, cls=flight216.TimedTrain):
    config(arm)
    p = flight221.make(seed, task, "split", cls)
    p.arm = arm
    if arm != "split":
        p.updates_factory = GroupUpdates
    return p


study = FlightStudy(
    ARMS,
    TEST,
    ROOT / "start",
    "split",
    config,
    make,
    previous_load=flight221.study.load,
    flags=flags,
    checkpoints=(),
    episode=flight217.episode,
)

if __name__ == "__main__":
    study.main(__doc__)
