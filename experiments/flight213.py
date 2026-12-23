"""R213. Matched fixed and decision-centered charts from the R212 scalar streams."""

from experiments.flight197 import setup
from experiments.flight203 import Limited
from experiments.flight212 import ROOT as PREVIOUS
from experiments.flight212 import config as previous_config
from experiments.flight212 import load as previous_load
from experiments.flight_training import CAP as CAP
from experiments.flight_training import GROUPS as GROUPS
from experiments.flight_training import LIMIT as LIMIT
from experiments.flight_training import FlightStudy, Frozen, Train
from namp import RegionPlanner as RegionPlanner
from namp.candidate import schedule
from scenarios.flight203 import TASKS as TASKS

ROOT = PREVIOUS.parent / "portability213"
SOURCE = PREVIOUS / "scalar"
ARMS = ("fixed", "centered")
TEST = range(213201, 213233)


def config(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return previous_config("scalar")


def flags(arm):
    return dict(
        limit_by_span=True,
        center_on_state=arm == "centered",
    )


def make(seed, task, arm, cls=Train):
    p = setup(Limited(seed, task), cls, legacy_regions=False, config=config(arm))
    p.root_scheduler = schedule
    p.prioritize_inherited = True
    for name, value in flags(arm).items():
        setattr(p, name, value)
    p.signed_mode = "scalar"
    p.audit_channels = cls is Frozen
    return p


study = FlightStudy(
    ARMS,
    TEST,
    SOURCE,
    "scalar",
    config,
    make,
    previous_load=previous_load,
    flags=flags,
    checkpoints=(4, 7, 10, 12),
)
BANKS = study.banks
tasks = study.tasks
load = study.load
worker = study.worker
run_stream = study.run_stream
train = study.train

if __name__ == "__main__":
    study.main(__doc__)
