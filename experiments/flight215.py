"""R215. Continue identical R214 streams under the historical and negative stopped rules."""

from experiments import flight214
from experiments.flight_training import FlightStudy, Train

ROOT = flight214.ROOT.parent / "portability215"
SOURCE = flight214.ROOT / "r214"
ARMS = ("r214", "negative")
TEST = range(215201, 215233)


def config(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return flight214.config("r214")


def flags(arm):
    return dict(**flight214.flags("r214"), stopped_value=None if arm == "r214" else -1.0)


def make(seed, task, arm, cls=Train):
    if arm not in ARMS:
        raise ValueError(arm)
    p = flight214.make(seed, task, "r214", cls)
    p.stopped_value = flags(arm)["stopped_value"]
    return p


study = FlightStudy(
    ARMS,
    TEST,
    SOURCE,
    "r214",
    config,
    make,
    previous_load=flight214.load,
    flags=flags,
    checkpoints=tuple(range(1, 14)),
)

if __name__ == "__main__":
    study.main(__doc__)
