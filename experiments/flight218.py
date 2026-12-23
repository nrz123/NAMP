"""R218. Independent continuations from the R217 twenty-cell banks."""

from dataclasses import asdict

from experiments import flight216, flight217
from experiments.flight_training import FlightStudy
from namp.filtered import FilteredPolicy

ROOT = flight217.ROOT.parent / "portability218"
SOURCE = flight217.ROOT / "20"
POLICIES = {
    "A": flight216.POLICIES["fixed"],
    "B": FilteredPolicy(gap=0.10),
    "C": FilteredPolicy(arrival=0.025),
    "D": FilteredPolicy(gap=0.10, top_k=3),
    "E": FilteredPolicy(gap=0.10, top_k=3, arrival=0.025),
}
ARMS = tuple(POLICIES)
TEST = range(218201, 218217)


def config(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return flight217.config("20")


def flags(arm):
    return {**flight217.flags("20"), "diffusion": asdict(POLICIES[arm])}


def make(seed, task, arm, cls=flight216.TimedTrain):
    p = flight217.make(seed, task, "20", cls)
    p.arm = arm
    p.soft_policy = POLICIES[arm]
    return p


study = FlightStudy(
    ARMS,
    TEST,
    SOURCE,
    "20",
    config,
    make,
    previous_load=flight217.study.load,
    flags=flags,
    checkpoints=(),
    episode=flight217.episode,
)

if __name__ == "__main__":
    study.main(__doc__)
