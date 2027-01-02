"""Full NAMP with controlled resource-only and direction comparators."""

from time import process_time

from experiments import flight254
from experiments.flight235 import Timed
from namp.deadline_review import BudgetReview, DeadlineReview, GeometricDeadline
from scenarios.flight255 import DeadlineFlight

VARIANTS = {"Budget": BudgetReview, "R255": DeadlineReview, "GeoRisk": GeometricDeadline}


def make(seed, env, arm, cls=Timed):
    if arm not in VARIANTS:
        return flight254.make(seed, env, arm, cls)
    p = flight254.make(seed, env, "R254", cls)
    start = process_time()
    p.guidance = DeadlineFlight(env)
    p.updates_factory = VARIANTS[arm]
    p.start_cost += process_time() - start
    return p
