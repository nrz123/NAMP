"""Full joint Flight203 planner on one fixed, nested grid per trajectory."""

from time import process_time

from experiments import flight218
from experiments.flight_training import Frozen
from namp.anchor_decay import AnchorDecay
from namp.fixed_grid import GridRules
from namp.interface import use_fixed_grid

# Position, attitude, linear velocity and angular velocity, in physical units.
DEFAULT = GridRules(
    (5.0, 5.0, 1.0, 0.75, 0.75, 1.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0), widths=(2, 1)
)


def remaining_calls(env):
    return env.ceiling - (env.calls - env.steps)


def make(seed, task, cls=Frozen, *, rules=DEFAULT, decay=AnchorDecay()):
    p = flight218.make(seed, task, "A", cls)
    begin = process_time()
    p.arm = "fixed_grid"
    p.remaining_calls = remaining_calls
    p.direct_interpolation = False
    use_fixed_grid(p, rules, decay)
    p.start_cost += process_time() - begin
    return p
