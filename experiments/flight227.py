"""R227. Span-independent coarsening and directed passage between neighbors."""

from time import process_time

from experiments import flight226
from experiments.flight226 import plan as plan
from experiments.flight_training import Frozen
from namp.focused import Focus
from namp.passage import FocusedPassage, PassageUpdates, PathCache


def make(seed, task, cls=Frozen, *, budget=flight226.DEEP, focus=Focus(), **kwargs):
    p = flight226.make(seed, task, cls, budget=budget, focus=focus, **kwargs)
    begin = process_time()
    p.limit_by_span = False
    p.arm = "passage"
    p.updates_factory = FocusedPassage if focus is not None else PassageUpdates
    p.paths = PathCache(p.boundary, p.translation_axes)
    p.start_cost += process_time() - begin
    return p
