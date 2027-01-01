"""R233. Joint fine controls, multiscale scoring and verified trajectory reuse."""

from time import process_time

from experiments import flight226, flight230
from experiments.flight230 import plan as plan
from experiments.flight_training import Frozen
from namp.continuity import RoutePassage, remember, review
from scenarios.flight_guidance import FlightGuidance


def make(seed, task, cls=Frozen, *, budget=flight226.DEEP, diverse=False):
    p = flight230.make(seed, task, cls, budget=budget)
    begin = process_time()
    p.arm = "continuity"
    p.original_controls = p.partial_controls
    p.tail_cap = (len(p.actions) + 1 + len(p.partial_controls)) * (p.review_horizon - 1)
    p.guidance = FlightGuidance(p.boundary.env)
    p.diverse = diverse
    p.suffix = ()
    p.remember_route = remember
    p.review_action = review
    p.updates_factory = RoutePassage
    p.start_cost += process_time() - begin
    return p
