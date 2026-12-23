"""R216. Continue paired R215 negative checkpoints with four diffusion policies."""

import gc
from copy import copy
from dataclasses import asdict

from experiments import flight215
from experiments.flight197 import Training
from experiments.flight_training import FlightStudy, Train, _episode
from experiments.hover181 import Deadline
from namp.soft_policy import SoftPolicy, SoftUpdates

ROOT = flight215.ROOT.parent / "portability216"
SOURCE = flight215.ROOT / "negative"
POLICIES = {
    "greedy": None,
    "fixed": SoftPolicy(),
    "cool": SoftPolicy(decay=0.5),
    "top3": SoftPolicy(top_k=3),
}
ARMS = tuple(POLICIES)
TEST = range(216201, 216233)


def config(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return flight215.config("negative")


def flags(arm):
    policy = POLICIES[arm]
    return dict(**flight215.flags("negative"), diffusion=asdict(policy) if policy else None)


class InvalidClock(Exception):
    pass


class TimedTrain(Train):
    def plan(self, **kwargs):
        decision = super().plan(**kwargs)
        if Training.costs[-1][1] <= 0:
            raise InvalidClock
        return decision


def make(seed, task, arm, cls=TimedTrain):
    p = flight215.make(seed, task, "negative", cls)
    p.arm = arm
    p.soft_policy = POLICIES[arm]
    if p.soft_policy:
        p.updates_factory = SoftUpdates
    return p


def episode(base, p, updates):
    # A timeout interrupts a plan, before trajectory.collect settles any feedback.
    # Isolate new nodes on each attempt. No visits or C updates until settlement.
    restarts = []
    seed, task, arm = p.boundary.env.seed, p.boundary.env.task, p.arm
    for attempt in range(10):
        source = copy(base)
        source.tree = base.tree.copy()
        try:
            rec = _episode(source, p, updates)
            rec["restarts"] = restarts
            return p, rec
        except (RuntimeError, Deadline, InvalidClock) as err:
            if (
                isinstance(err, RuntimeError)
                and str(err) != "training decision exceeded budget"
            ):
                raise
            if attempt == 9:
                raise
            reason = "clock" if isinstance(err, InvalidClock) else "cpu"
            print("restart", arm, seed, reason, len(Training.costs), flush=True)
            restarts.append([reason, len(Training.costs)])
        p = make(seed, task, arm)
        gc.collect()


study = FlightStudy(
    ARMS,
    TEST,
    SOURCE,
    "negative",
    config,
    make,
    previous_load=flight215.study.load,
    flags=flags,
    checkpoints=(7,),
    episode=episode,
)

if __name__ == "__main__":
    study.main(__doc__)
