"""R234. Feedback renewal, paired lateral probes and verified switching."""

from time import process_time

from experiments import flight226, flight233
from experiments.flight233 import plan as plan
from experiments.flight_training import Frozen
from namp.route_feedback import FeedbackPassage, commit
from scenarios.flight_guidance import RouteGuidance


def make(seed, task, cls=Frozen, *, budget=flight226.DEEP):
    p = flight233.make(seed, task, cls, budget=budget, diverse=True)
    begin = process_time()
    p.arm = "feedback"
    p.feedback = None
    p.guidance = RouteGuidance(p.boundary.env)
    p.remember_route = commit
    p.updates_factory = FeedbackPassage
    p.start_cost += process_time() - begin
    return p
