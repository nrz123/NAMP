"""R239. Compare two allocations of identical feedback candidates."""

from functools import partial
from time import process_time

from experiments.flight235 import Timed
from experiments.flight238 import fast
from namp.region_routes import RouteField, RoutePassage


def make(seed, env, arm, cls=Timed):
    if arm not in ("R238", "geometry", "value"):
        raise ValueError(arm)
    p = fast(seed, env, cls)
    start = process_time()
    p.route_log = None
    if arm != "R238":
        p.region_guidance = arm == "value"
        p.memory.field_type = partial(
            RouteField, whole_goal=env.whole_goal, unknown_variance=p.c.unknown_std**2
        )
        p.updates_factory = RoutePassage
    p.start_cost += process_time() - start
    return p
