"""R248 controller with evidence-dependent work at the first full search."""

from time import process_time

from experiments import flight248
from experiments.flight235 import Timed
from namp.adaptive_discovery import AdaptiveDiscovery, schedule


def make(seed, env, arm, cls=Timed):
    if arm != "R249":
        return flight248.make(seed, env, arm, cls)
    p = flight248.make(seed, env, "R248", cls)
    start = process_time()
    p.updates_factory = AdaptiveDiscovery
    p.root_scheduler = schedule
    p.start_cost += process_time() - start
    return p
