"""Keep R251 discovery and checkpoints, condition the entire rolling horizon."""

from time import process_time

from experiments import flight251
from experiments.flight235 import Timed
from namp.horizon import HorizonReview
from scenarios.flight252 import HorizonFlight


def make(seed, env, arm, cls=Timed):
    if arm != "R252":
        return flight251.make(seed, env, arm, cls)
    p = flight251.make(seed, env, "R251", cls)
    start = process_time()
    p.guidance = HorizonFlight(env)
    p.updates_factory = HorizonReview
    p.start_cost += process_time() - start
    return p
