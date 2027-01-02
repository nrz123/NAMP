"""R247 shares the R246 starting model and core budgets."""

from time import process_time

from experiments import flight246
from experiments.flight235 import Timed
from namp.protected import ActionPaths, ProtectedReview, allocation


def make(seed, env, arm, cls=Timed):
    if arm != "R247":
        return flight246.make(seed, env, arm, cls)
    p = flight246.make(seed, env, "R246", cls)
    start = process_time()
    p.paths = ActionPaths(p.boundary, p.translation_axes)
    p.updates_factory = ProtectedReview
    p.root_scheduler = allocation
    p.start_cost += process_time() - start
    return p
