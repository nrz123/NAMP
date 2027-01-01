"""R230. Entry-conditioned interface sampling and finite physical progress."""

from functools import partial
from time import process_time

from experiments import flight226, flight229
from experiments.flight229 import plan as plan
from experiments.flight_training import Frozen
from namp.entry import EntryField, EntryPassage
from namp.progress import review


def make(seed, task, cls=Frozen, *, budget=flight226.DEEP, review_horizon=5, refinement_cap=32):
    p = flight229.make(
        seed,
        task,
        cls,
        budget=budget,
        review_horizon=review_horizon,
        refinement_cap=refinement_cap,
    )
    begin = process_time()
    p.arm = "entry"
    p.memory.field_type = partial(
        EntryField, whole_goal=p.boundary.env.whole_goal, unknown_variance=p.c.unknown_std**2
    )
    p.partial_controls = p.boundary.env.intermediate_controls(p.probe_actions)
    p.review_action = review
    p.review_weight = p.soft_policy.temperature
    p.updates_factory = EntryPassage
    p.start_cost += process_time() - begin
    return p
