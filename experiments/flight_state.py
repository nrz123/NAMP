"""Current flight planner. Exact bottom states and signed X, V, R region banks."""

from functools import partial

from experiments import flight_anchor
from experiments.flight222 import GroupUpdates
from experiments.flight_training import Frozen
from namp import AnchorDecay
from namp.group_values import GroupField
from namp.state_nodes import ConditionalStateGraph, StateUpdates
from scenarios.flight221 import SplitUpdates

GROUPS = ((0, 1, 2), (6, 7, 8), (3, 4, 5, 9, 10, 11))


class PhysicalUpdates(StateUpdates, SplitUpdates):
    pass


class ConditionalUpdates(StateUpdates, GroupUpdates):
    model_type = ConditionalStateGraph


def make(seed, task, arm="exact", cls=Frozen, *, anchor_decay=AnchorDecay()):
    p = flight_anchor.make(seed, task, arm, cls, anchor_decay=anchor_decay)
    p.boundary.exact_nodes = True
    p.memory.field_type = partial(
        GroupField, groups=GROUPS, unknown_variance=p.c.unknown_std**2
    )
    # This entry uses vector records directly, not the historical scalar audit ledger.
    p.audit_channels = False
    p.updates_factory = PhysicalUpdates if arm == "split" else ConditionalUpdates
    return p
