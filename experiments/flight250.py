"""Two matched drift-aware NAMP arms with a common discovery policy bank."""

from time import process_time

from experiments import flight249
from experiments.flight235 import Timed
from namp.risk_discovery import LocalDiscovery, RiskDiscovery, schedule
from scenarios.flight250 import DriftFlight


def make(seed, env, arm, cls=Timed):
    if arm not in ("R250L", "R250"):
        return flight249.make(seed, env, arm, cls)
    p = flight249.make(seed, env, "R249", cls)
    start = process_time()
    p.guidance = DriftFlight(env)
    p.updates_factory = RiskDiscovery if arm == "R250" else LocalDiscovery
    p.root_scheduler = schedule
    p.start_cost += process_time() - start
    return p
