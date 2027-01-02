"""Keep R256, the shared checkpoints and the three joint sweeps intact."""

from time import process_time

from experiments import flight256
from experiments.flight235 import Timed
from namp.distant_review import DistantReview, LeanReview, SpanReview

VARIANTS = {"Lean": LeanReview, "Span": SpanReview, "R257": DistantReview}


def make(seed, env, arm, cls=Timed):
    if arm not in VARIANTS:
        return flight256.make(seed, env, arm, cls)
    p = flight256.make(seed, env, "R256", cls)
    start = process_time()
    p.updates_factory = VARIANTS[arm]
    p.start_cost += process_time() - start
    return p
