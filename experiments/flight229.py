"""R229. Refine uncertain interfaces and verify candidate continuations."""

from functools import partial
from time import process_time

from experiments import flight226, flight228
from experiments.flight228 import plan as plan
from experiments.flight_training import Frozen
from namp.continuation import review
from namp.refinement import AdaptivePassage, PhysicalField


def make(
    seed, task, cls=Frozen, *, budget=flight226.DEEP, review_horizon=6, refinement_cap=192
):
    if (
        type(review_horizon) is not int
        or review_horizon < 1
        or type(refinement_cap) is not int
        or refinement_cap < 0
    ):
        raise ValueError("use a positive verification horizon and nonnegative extra budget")
    p = flight228.make(seed, task, cls, budget=budget)
    begin = process_time()
    p.arm = "adaptive_passage"
    p.memory.field_type = partial(
        PhysicalField, whole_goal=p.boundary.env.whole_goal, unknown_variance=p.c.unknown_std**2
    )
    p.extra_actions = tuple(a for a in p.actions if a not in p.probe_actions)
    p.refinement_cap = refinement_cap
    p.review_horizon = review_horizon
    p.review_action = review
    p.updates_factory = AdaptivePassage
    p.start_cost += process_time() - begin
    return p
