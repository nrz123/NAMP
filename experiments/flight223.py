"""R223 full flights from identical R222 exact checkpoints, with isolated learning."""

import os
from pathlib import Path

from experiments import flight216, flight217, flight222, flight_factors, flight_markov
from experiments.flight_training import FlightStudy

ROOT = Path(os.environ.get("NAMP_R223", "../r223"))
TEST = range(223201, 223217)
ARMS = ("markov", "factors")


def config(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return flight222.config("exact")


def make(seed, task, arm, cls=flight216.TimedTrain):
    config(arm)
    version = flight_factors if arm == "factors" else flight_markov
    p = version.make(seed, task, cls)
    p.arm = arm
    return p


def flags(arm):
    return dict(
        **{**flight222.flags("exact"), "translation_scope": "all"},
        exact_nodes=True,
        grouped_values=True,
        anchor_decay=True,
        shared_rotation=True,
        independent_graphs=arm == "factors",
        signed_inputs=arm == "factors",
    )


study = FlightStudy(
    ARMS,
    TEST,
    ROOT / "start",
    "exact",
    config,
    make,
    previous_load=flight222.study.load,
    flags=flags,
    checkpoints=(),
    episode=flight217.episode,
)

if __name__ == "__main__":
    study.main(__doc__)
