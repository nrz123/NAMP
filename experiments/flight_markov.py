"""Full NAMP with factored motion, linked support and signed region values."""

from experiments import flight_state
from experiments.flight_training import Frozen
from namp import AnchorDecay
from namp.markov import MarkovGraph
from scenarios.flight_markov import GroupedMotion


class MarkovUpdates(flight_state.ConditionalUpdates):
    model_type = MarkovGraph

    def predict(self, planner, source, actions):
        if self.motion is None:
            self.motion = GroupedMotion(planner.boundary)
        super().predict(planner, source, actions)

    def successor_label(self, target, point):
        return ("groups", self.motion.endpoints[target])


def make(seed, task, cls=Frozen, *, anchor_decay=AnchorDecay()):
    p = flight_state.make(seed, task, "exact", cls, anchor_decay=anchor_decay)
    p.translation_scope = "all"
    p.updates_factory = MarkovUpdates
    return p
