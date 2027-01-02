"""R236. Timed control proposals and nonterminal recovery in the full joint planner."""

from dataclasses import replace
from time import process_time

from experiments import flight226, flight235
from experiments.flight226 import plan as plan
from namp.deadline import DeadlinePassage, GuardedPassage
from scenarios.flight_guidance import LocalClearance


def make(
    seed,
    task,
    cls=flight235.Timed,
    *,
    budget=flight226.DEEP,
    widen_rates=False,
    align_domain=False,
    guarded=False,
):
    p = flight235.make(seed, task, cls, budget=budget, wider=True)
    begin = process_time()
    p.arm = "deadline"
    if widen_rates or align_domain or guarded:
        # Only the change of roll and pitch rates is widened. No physical
        # constraints or bounds on attitude, position or yaw rate change.
        r = p.grid_rules.radii
        p.grid_rules = replace(p.grid_rules, radii=(*r[:9], 2 * r[9], 2 * r[10], r[11]))
    if align_domain or guarded:
        # The grid stays fixed. A change from -tilt to +tilt can be larger
        # than the one-sided attitude limit while both states are admissible.
        r = p.grid_rules.radii
        p.grid_rules = replace(p.grid_rules, radii=(*r[:3], 2 * r[3], 2 * r[4], *r[5:]))
        p.guidance = LocalClearance(p.boundary.env)
    p.updates_factory = GuardedPassage if guarded else DeadlinePassage
    p.start_cost += process_time() - begin
    return p
