"""R220. Paired motion reuse, with independent continuations from R218 A."""

from experiments import flight216, flight217, flight218, flight219
from experiments.flight_training import FlightStudy

SOURCE = flight219.SOURCE
AXES = {"off": (), "xy": (0, 1), "xyz": (0, 1, 2), "coarse": (0, 1, 2)}
TEST = range(220201, 220217)


def config(arm):
    if arm not in AXES:
        raise ValueError(arm)
    return flight219.config("recursive")


def scope(arm):
    return "coarse" if arm == "coarse" else "all"


def make(seed, task, arm="coarse", cls=flight216.TimedTrain):
    config(arm)
    p = flight219.make(
        seed, task, cls=cls, translation_axes=AXES[arm], translation_scope=scope(arm)
    )
    p.arm = arm
    return p


def flags(arm):
    return dict(
        **flight219.flags("recursive"),
        translation_axes=list(AXES[arm]),
        translation_scope=scope(arm),
    )


study = FlightStudy(
    tuple(AXES),
    TEST,
    SOURCE,
    "A",
    config,
    make,
    previous_load=flight218.study.load,
    flags=flags,
    checkpoints=(),
    episode=flight217.episode,
)

if __name__ == "__main__":
    study.main(__doc__)
