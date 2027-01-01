"""R217: raise only the adaptive grid ceiling of R216 fixed-temperature diffusion."""

from copy import copy
from dataclasses import replace

from experiments import flight216
from experiments.flight197 import Training, setup
from experiments.flight203 import Limited
from experiments.flight_training import FlightStudy, _episode
from experiments.hover180_run import Exhausted
from experiments.hover181 import Deadline
from namp.candidate import schedule
from namp.soft_policy import SoftUpdates

ROOT = flight216.ROOT.parent / "portability217"
SOURCE = flight216.ROOT / "fixed"
ARMS = ("10", "20", "40", "80", "160", "open")
TEST = range(217201, 217217)


def config(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    # A new direct fine cell needs a witnessed transition. There can be at
    # most 4000 such calls in a decision, plus the root.
    return replace(flight216.config("fixed"), budget_cap=10**9 if arm == "open" else int(arm))


def flags(arm):
    return flight216.flags("fixed")


def make(seed, task, arm, cls=flight216.TimedTrain):
    # A metered variant can supply its own anchors and event checks before calibration.
    env = task if isinstance(task, Limited) else Limited(seed, task)
    if env.seed != seed:
        raise ValueError("inconsistent flight seed")
    p = setup(env, cls, legacy_regions=False, config=config(arm))
    p.arm = arm
    p.root_scheduler = schedule
    p.prioritize_inherited = True
    for name, value in flags(arm).items():
        if name != "diffusion":
            setattr(p, name, value)
    p.signed_mode = "scalar"
    p.audit_channels = False
    p.soft_policy = flight216.POLICIES["fixed"]
    p.updates_factory = SoftUpdates
    return p


def episode(base, p, updates):
    # No retries. Pair settlement happens only after ALL plans in the window.
    source = copy(base)
    source.tree = base.tree.copy()
    try:
        record = _episode(source, p, updates)
        return p, dict(**record, cutoff=None)
    except (Deadline, Exhausted, flight216.InvalidClock, RuntimeError) as err:
        if isinstance(err, RuntimeError) and str(err) != "training decision exceeded budget":
            raise
        reason = "calls" if isinstance(err, Exhausted) else "cpu"
        if isinstance(err, flight216.InvalidClock):
            reason = "clock"
        assert not p.C.updates and p.branch == base.branch + 1
        p.tree = base.tree
        p.successful_directions = base.successful_directions
        print("cut", p.arm, p.boundary.env.seed, reason, flush=True)
        return p, dict(
            event=None,
            window=dict(pairs=[], updates=[], steps=[]),
            costs=Training.costs.copy(),
            cutoff=reason,
            metrics=dict(p.metrics),
            contexts=len(p.tree),
            updates=updates,
        )


study = FlightStudy(
    ARMS,
    TEST,
    SOURCE,
    "fixed",
    config,
    make,
    previous_load=flight216.study.load,
    flags=flags,
    checkpoints=(),
    episode=episode,
)

if __name__ == "__main__":
    study.main(__doc__)
