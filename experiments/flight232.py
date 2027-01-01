"""R232. Measured joint control proposals and goal clearance on Flight203."""

from time import process_time

import numpy as np

from experiments import flight226, flight230, flight231
from experiments.flight231 import plan as plan
from experiments.flight_training import Frozen
from namp.intercept import GuardedPassage, InterceptPassage


def make(seed, task, cls=Frozen, *, budget=flight226.DEEP, guarded=False):
    api = flight230 if guarded else flight231
    p = api.make(seed, task, cls, budget=budget)
    begin = process_time()
    p.arm = "guarded" if guarded else "intercept"
    env = p.boundary.env
    p.fixed_controls = p.partial_controls
    p.goal_residual = lambda state: np.asarray(state[:3]) - env.goal
    p.goal_margin = lambda state: env.radius - float(np.linalg.norm(p.goal_residual(state)))
    p.fit_damping = env.radius if guarded else env.radius / 6
    p.fit_bound = 1.0 if guarded else None
    if not guarded:
        p.review_safety_power = 5
    p.updates_factory = GuardedPassage if guarded else InterceptPassage
    p.start_cost += process_time() - begin
    return p
