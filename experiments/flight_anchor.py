"""Current flight planner with geometry-based initial values and R222-compatible banks."""

from experiments import flight222
from experiments.flight_training import Frozen
from namp import AnchorDecay


def make(seed, task, arm="split", cls=Frozen, *, anchor_decay=AnchorDecay()):
    """Keep each historical arm reproducible, choose the new prior before binding its chart."""
    p = flight222.make(seed, task, arm, cls)
    if p.memory.field is not None:
        raise RuntimeError("distance initialization must be configured before binding regions")
    p.memory.anchor_decay = anchor_decay
    return p
