"""NAMP with separate probability graphs and signed value features for C."""

from time import process_time

from experiments import flight_markov
from experiments.flight_training import Frozen
from namp import AnchorDecay
from namp.factor_transport import FactorCoarse, FactorFine
from namp.markov import Blocks
from namp.value_input import ValuePriorC


class FactorUpdates(flight_markov.MarkovUpdates):
    model_type = FactorFine
    coarse_model_type = FactorCoarse

    def successor_label(self, target, point):
        return ("groups", target)


def make(seed, task, cls=Frozen, *, anchor_decay=AnchorDecay()):
    p = flight_markov.make(seed, task, cls, anchor_decay=anchor_decay)
    start = process_time()
    p.updates_factory = FactorUpdates
    p.boundary.deferred_type = Blocks
    prior = ValuePriorC(p.d, p.c.c_window, p.c.seed)
    prior.restore_weights(p.C.checkpoint_weights())
    p.C = prior
    p.start_cost += process_time() - start
    return p
