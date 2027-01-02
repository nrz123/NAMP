"""Frozen R240 variants. The R238 planner stays intact as the reference."""

from functools import partial
from time import process_time

from experiments.flight235 import Timed
from experiments.flight238 import fast
from namp.distant_routes import DistantPassage
from namp.region_routes import RouteField
from scenarios.flight240 import DistantFlight

MODES = {
    "R238": (None, False),
    "geometry": ("geometry", False),
    "far": ("value", False),
    "wind": (None, True),
    "geometry_wind": ("geometry", True),
    "joint": ("value", True),
}


def make(seed, env, arm, cls=Timed):
    mode, robust = MODES[arm]
    p = fast(seed, env, cls)
    start = process_time()
    p.audit = {}
    p.target_mode = mode
    p.robust = robust
    if mode:
        p.memory.field_type = partial(
            RouteField, whole_goal=env.whole_goal, unknown_variance=p.c.unknown_std**2
        )
    if mode or robust:
        p.guidance = DistantFlight(env)
        p.updates_factory = DistantPassage
    p.start_cost += process_time() - start
    return p
