"""Keep the inherited R247 joint planner and add post-discovery feedback tracking."""

from time import process_time

from experiments import flight247
from experiments.flight235 import Timed
from namp.rolling_recovery import RollingRecovery
from scenarios.flight248 import PassageFlight


def make(seed, env, arm, cls=Timed):
    if arm != "R248":
        return flight247.make(seed, env, arm, cls)
    p = flight247.make(seed, env, "R247", cls)
    start = process_time()
    p.preference = (-10, 0.0)
    p.guidance = PassageFlight(env)
    p.updates_factory = RollingRecovery
    p.start_cost += process_time() - start
    return p
