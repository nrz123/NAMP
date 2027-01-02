"""R251 uses the warm R250L joint planner with conditional transitions."""

from time import process_time

from experiments import flight250
from experiments.flight235 import Timed
from namp.reserve import ReserveReview
from scenarios.flight251 import ChanceFlight


def make(seed, env, arm, cls=Timed):
    if arm != "R251":
        return flight250.make(seed, env, arm, cls)
    p = flight250.make(seed, env, "R250L", cls)
    start = process_time()
    p.guidance = ChanceFlight(env)
    p.updates_factory = ReserveReview
    p.start_cost += process_time() - start
    return p
