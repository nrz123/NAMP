"""Use the R257 planner, retaining the calibrated grid and the original core."""

from time import process_time

from experiments import flight257
from experiments.flight235 import Timed
from namp.guarded_review import GuardedReview, PaceReview, TrustReview

VARIANTS = {"Pace": PaceReview, "Trust": TrustReview, "R258": GuardedReview}


def make(seed, env, arm, cls=Timed):
    if arm not in VARIANTS:
        return flight257.make(seed, env, arm, cls)
    p = flight257.make(seed, env, "R257", cls)
    start = process_time()
    p.updates_factory = VARIANTS[arm]
    p.start_cost += process_time() - start
    return p
