"""R258 controls, with a frozen route prior and dynamic screening variants."""

from time import process_time

from experiments import flight258
from experiments.flight235 import Timed
from namp.route_risk import RiskReview, RouteReview
from scenarios.flight259 import outcome

VARIANTS = {"Route": RouteReview, "R259": RiskReview}


def make(seed, env, arm, cls=Timed):
    if arm not in VARIANTS:
        return flight258.make(seed, env, arm, cls)
    p = flight258.make(seed, env, "Pace", cls)
    start = process_time()
    p.route_forecast = outcome
    p.updates_factory = VARIANTS[arm]
    p.start_cost += process_time() - start
    return p
