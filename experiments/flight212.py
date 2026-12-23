"""Signed and scalar NAMP continuations from R211 p3."""

from experiments.flight197 import setup
from experiments.flight203 import Limited
from experiments.flight211 import ROOT as PREVIOUS
from experiments.flight211 import config as previous_config
from experiments.flight211 import load as previous_load
from experiments.flight_training import CAP as CAP
from experiments.flight_training import GROUPS as GROUPS
from experiments.flight_training import LIMIT as LIMIT
from experiments.flight_training import FlightStudy, Frozen, Train
from namp import RegionPlanner as RegionPlanner
from namp.candidate import schedule
from namp.signed import MODES, retry
from scenarios.flight203 import TASKS as TASKS

ROOT = PREVIOUS.parent / "portability212"
SOURCE = PREVIOUS / "p3"
ARMS = MODES
TEST = range(212201, 212233)


def config(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return previous_config("p3")


def make(seed, task, arm, cls=Train):
    p = setup(Limited(seed, task), cls, legacy_regions=False, config=config(arm))
    p.root_scheduler = schedule
    p.prioritize_inherited = True
    p.signed_mode = arm
    p.audit_channels = cls is Frozen
    if arm == "retry":
        p.conflict_priority = retry
    return p


study = FlightStudy(ARMS, TEST, SOURCE, "p3", config, make, previous_load=previous_load)
BANKS = study.banks
tasks = study.tasks
load = study.load
worker = study.worker
run_stream = study.run_stream
train = study.train

if __name__ == "__main__":
    study.main(__doc__)
