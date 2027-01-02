"""R245 uses R244's controller, checkpoint streams and per-decision limits."""

from time import process_time

from experiments import flight244
from experiments.flight235 import Timed
from namp.recovery_review import RecoveryReview
from scenarios.flight245 import RecoveryFlight


def make(seed, env, arm, cls=Timed):
    if arm != "R245":
        return flight244.make(seed, env, arm, cls)
    p = flight244.make(seed, env, "R244", cls)
    start = process_time()
    p.guidance = RecoveryFlight(env)
    p.updates_factory = RecoveryReview
    p.start_cost += process_time() - start
    return p
