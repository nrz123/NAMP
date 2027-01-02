"""Matched R256 successor and held-route experiments."""

from time import process_time

from experiments import flight255
from experiments.flight235 import Timed
from namp.successor_review import HeldReview, SuccessorReview


def make(seed, env, arm, cls=Timed):
    if arm not in ("Hold", "R256"):
        return flight255.make(seed, env, arm, cls)
    p = flight255.make(seed, env, "Budget", cls)
    start = process_time()
    p.updates_factory = HeldReview if arm == "Hold" else SuccessorReview
    p.start_cost += process_time() - start
    return p
