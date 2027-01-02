"""Hook the first completed value backup, without replacing the joint planner."""

from time import process_time

from experiments import flight253
from experiments.flight235 import Timed
from namp.advance_review import AdvanceReview, GeometricReview


class AfterBackup:
    def _schedule_pass(self, graph, passes, attempts):
        if len(passes) == 1:
            self.increment.propose_after_backup(self)
        return super()._schedule_pass(graph, passes, attempts)


def make(seed, env, arm, cls=Timed):
    if arm not in ("R254", "Geom"):
        return flight253.make(seed, env, arm, cls)
    start = process_time()

    class Integrated(AfterBackup, cls):
        pass

    setup = process_time() - start
    p = flight253.make(seed, env, "R253", Integrated)
    p.updates_factory = AdvanceReview if arm == "R254" else GeometricReview
    p.start_cost += setup
    return p
