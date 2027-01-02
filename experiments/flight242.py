"""Matched R241 and R242 configurations using the same two R223 snapshots."""

from time import process_time

from experiments import flight241
from experiments.flight235 import Timed
from namp.distant_routes import DistantPassage
from namp.early_review import IncrementalReview, WarningReview
from namp.entry_choice import EntryChoice
from namp.rolling_faces import Evidence, TimedGraph
from scenarios.flight242 import WarningFlight


class Baseline(TimedGraph, EntryChoice):
    pass


class Wind(TimedGraph, DistantPassage):
    pass


ENGINES = {"reach": Baseline, "wind": Wind, "rebuild": WarningReview, "R242": IncrementalReview}


def make(seed, env, arm, cls=Timed):
    p = flight241.make(seed, env, "wind" if arm == "wind" else "reach", cls)
    now = process_time()
    p.updates_factory = ENGINES[arm]
    if arm in ("R242", "rebuild"):
        p.last_warning = -3
        p.guidance = WarningFlight(env)
        if arm == "R242":
            p.face_evidence = Evidence()
            p.extra_evidence = Evidence()
    p.start_cost += process_time() - now
    return p
