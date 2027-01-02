"""Use the verified departure bank after the complete joint value passes."""

from time import process_time

from experiments import flight252
from experiments.flight235 import Timed
from namp.prefix_review import PrefixReview


class Ready:
    def _choose_action(self, graph, step, passes, credits):
        cached = self.increment.choose_ready(self, graph, step, passes, credits)
        if cached is not None:
            return cached
        return super()._choose_action(graph, step, passes, credits)


def make(seed, env, arm, cls=Timed):
    if arm != "R253":
        return flight252.make(seed, env, arm, cls)
    start = process_time()

    class Integrated(Ready, cls):
        pass

    setup = process_time() - start
    p = flight252.make(seed, env, "R252", Integrated)
    p.updates_factory = PrefixReview
    p.start_cost += setup
    return p
