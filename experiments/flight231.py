"""R231. Clocked entry-conditioned transitions on the full joint grid."""

from time import process_time

from experiments import flight226, flight230
from experiments.flight230 import plan as plan
from experiments.flight_training import Frozen
from namp.clock import TICKS, ClockPassage, rank_path


def make(seed, task, cls=Frozen, *, budget=flight226.DEEP, clock_cap=12):
    if type(clock_cap) is not int or clock_cap < 0:
        raise ValueError("expected nonnegative continuation budget")
    p = flight230.make(seed, task, cls, budget=budget)
    begin = process_time()
    p.arm = "clock"
    p.rank_path = rank_path
    p.clock_cap = clock_cap
    p.tick_decay = p.layer_decay ** (1 / TICKS)
    p.updates_factory = ClockPassage
    p.start_cost += process_time() - begin
    return p
