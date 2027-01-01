"""R235. Trigger the R234 multiscale planner when feedback tracking needs help."""

from dataclasses import replace
from time import process_time

from experiments import flight226, flight234
from experiments.flight226 import plan as plan
from experiments.flight_training import Frozen
from namp.adaptive_routes import AdaptivePassage, Thresholds, accept


def make(
    seed, task, cls=Frozen, *, budget=flight226.DEEP, thresholds=Thresholds(), wider=False
):
    p = flight234.make(seed, task, cls, budget=budget)
    begin = process_time()
    p.arm = "adaptive"
    if wider:
        # One more binary scale for reversals. The same box constrains every
        # forecast and every level, including the multiscale recovery planner.
        r = p.grid_rules.radii
        p.grid_rules = replace(p.grid_rules, radii=(*r[:6], 2 * r[6], 2 * r[7], *r[8:]))
    p.thresholds = thresholds
    p.expected = None
    p.last_gap = 0.0
    p.skip_count = 0
    p.remember_route = accept
    p.updates_factory = AdaptivePassage
    p.start_cost += process_time() - begin
    return p


class LimitByTime:
    """Experimental chain-layer cap. A coarse hop is not a calibrated clock."""

    def plan(self, *, alternative_level=None):
        saved = self.c
        env = self.boundary.env
        left = env.limit - env.steps
        if left < 1:
            raise RuntimeError("no control steps remaining")
        self.c = replace(saved, depth=min(saved.depth, left))
        try:
            return super().plan(alternative_level=alternative_level)
        finally:
            self.c = saved


class Timed(LimitByTime, Frozen):
    pass
