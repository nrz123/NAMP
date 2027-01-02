"""R245's fixed model and feedback controller, with on-demand interfaces."""

from time import process_time

from experiments import flight245
from experiments.flight235 import Timed
from namp.demand import DemandReview


def make(seed, env, arm, cls=Timed):
    if arm != "R246":
        return flight245.make(seed, env, arm, cls)
    p = flight245.make(seed, env, "R245", cls)
    start = process_time()
    p.fixed_draws = {}
    p.sample_banks = {}
    p.updates_factory = DemandReview
    p.start_cost += process_time() - start
    return p
