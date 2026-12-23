"""Five independent full-NAMP continuations from each R210 flight checkpoint."""

from dataclasses import replace

from experiments.flight197 import CONFIG, Training, setup
from experiments.flight203 import Limited
from experiments.flight210 import ROOT as PREVIOUS
from experiments.flight_training import CAP as CAP
from experiments.flight_training import GROUPS as GROUPS
from experiments.flight_training import LIMIT as LIMIT
from experiments.flight_training import FlightStudy
from namp import RegionPlanner as RegionPlanner
from namp.candidate import schedule
from scenarios.flight203 import TASKS as TASKS

ROOT = PREVIOUS.parent / "portability211"
SOURCE = PREVIOUS / "r210"
EXTRA = {"control": 1, "p1": 1, "p3": 3, "p6": 6, "p12": 12}
ARMS = tuple(EXTRA)
TEST = range(211201, 211233)


def config(arm):
    return replace(CONFIG, root_extra_iterations=EXTRA[arm])


def make(seed, task, arm, cls=Training):
    p = setup(Limited(seed, task), cls, legacy_regions=False, config=config(arm))
    p.root_scheduler = schedule
    p.prioritize_inherited = arm != "control"
    return p


study = FlightStudy(ARMS, TEST, SOURCE, "control", config, make)
BANKS = study.banks
tasks = study.tasks
load = study.load
worker = study.worker
run_stream = study.run_stream
train = study.train

if __name__ == "__main__":
    study.main(__doc__)
