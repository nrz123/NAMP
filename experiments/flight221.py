"""R221. Full-state, matched training from the two R220 coarse banks."""

import os
from pathlib import Path

from experiments import flight216, flight217, flight220
from experiments.flight_training import FlightStudy

ROOT = Path(os.environ.get("NAMP_R221", "../r221"))
TEST = range(221201, 221217)
ARMS = ("off", "coarse", "split")


def reference(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return "off" if arm == "off" else "coarse"


def config(arm):
    return flight220.config(reference(arm))


def flags(arm):
    return dict(**flight220.flags(reference(arm)), velocity_reuse=arm == "split")


def make(seed, task, arm, cls=flight216.TimedTrain):
    p = flight220.make(seed, task, reference(arm), cls)
    p.arm = arm
    if arm == "split":
        from scenarios.flight221 import SplitUpdates

        p.updates_factory = SplitUpdates
    return p


study = FlightStudy(
    ARMS,
    TEST,
    ROOT / "start",
    "coarse",
    config,
    make,
    previous_load=flight220.study.load,
    flags=flags,
    checkpoints=(),
    episode=flight217.episode,
)

if __name__ == "__main__":
    study.main(__doc__)
