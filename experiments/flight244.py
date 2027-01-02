"""R244 uses R243's controller, checkpoint streams and per-decision limits."""

from time import process_time

from experiments import flight243
from experiments.flight235 import Timed
from namp.confidence import ConfidenceReview
from scenarios.flight244 import ConfidenceFlight


def make(seed, env, arm, cls=Timed):
    if arm != "R244":
        return flight243.make(seed, env, arm, cls)
    p = flight243.make(seed, env, "R243", cls)
    start = process_time()
    p.guidance = ConfidenceFlight(env)
    p.updates_factory = ConfidenceReview
    p.start_cost += process_time() - start
    return p
