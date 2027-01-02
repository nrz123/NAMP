"""Preserve the two R223 streams and all original caps and dynamic models."""

from time import process_time

from experiments import flight242
from experiments.flight235 import Timed
from namp.timed_review import TimedReview
from scenarios.flight243 import TimedFlight


def make(seed, env, arm, cls=Timed):
    if arm != "R243":
        return flight242.make(seed, env, arm, cls)
    p = flight242.make(seed, env, "R242", cls)
    start = process_time()
    p.last_patch = -3
    p.guidance = TimedFlight(env)
    p.updates_factory = TimedReview
    p.start_cost += process_time() - start
    return p
