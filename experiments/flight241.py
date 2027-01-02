"""R241. Position support and conditional entry speeds in full joint NAMP."""

from time import process_time

from experiments import flight240
from experiments.flight235 import Timed
from namp.entry_choice import RULES, EntryChoice
from scenarios.flight241 import EntryFlight


def make(seed, env, arm, cls=Timed):
    if arm not in RULES:
        return flight240.make(seed, env, arm, cls)
    p = flight240.make(seed, env, "joint", cls)
    now = process_time()
    p.entry_rule = arm
    p.guidance = EntryFlight(env)
    p.updates_factory = EntryChoice
    p.start_cost += process_time() - now
    return p
