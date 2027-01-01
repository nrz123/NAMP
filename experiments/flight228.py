"""R228. Share paired draws across faces and test selected representative controls."""

from dataclasses import replace
from time import process_time

from experiments import flight227
from experiments.flight224 import DEFAULT
from experiments.flight227 import plan as plan
from experiments.flight_training import Frozen
from namp.shared_faces import PairedFaces, SampledPassage

PAIRED = replace(DEFAULT, samples=2)


def make(seed, task, cls=Frozen, *, rules=PAIRED, full_controls=False, **kwargs):
    """Two draws use common coordinates. Other counts use independent faces."""
    if kwargs.get("focus", True) is None:
        raise ValueError("R228 expects the focused planner")
    p = flight227.make(seed, task, cls, rules=rules, **kwargs)
    begin = process_time()
    p.arm = "shared_faces"
    p.face_design = PairedFaces if rules.samples == 2 else None
    # Hover's neutral control and signed single-control extremes. The
    # root's full action set and subsequent fine shortlists are unchanged.
    p.probe_actions = tuple(
        a for a in p.actions if full_controls or sum(u != 0 for u in a) <= 1
    )
    p.updates_factory = SampledPassage
    p.start_cost += process_time() - begin
    return p
