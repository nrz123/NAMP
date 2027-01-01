"""R225. Fixed-grid Flight203 with a trajectory-local joint physics cache."""

from time import process_time

from experiments import flight224
from experiments.flight_training import Frozen
from namp.oracle_reuse import Expansion, reuse_interfaces


def make(seed, task, cls=Frozen, *, expansion=Expansion(), **kwargs):
    p = flight224.make(seed, task, cls, **kwargs)
    begin = process_time()
    p.arm = "fixed_grid_reuse"
    reuse_interfaces(p, p.boundary.env.translation_axes, expansion)
    p.start_cost += process_time() - begin
    return p
