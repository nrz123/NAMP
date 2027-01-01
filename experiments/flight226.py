"""R226. Focused joint planning with explicit per-decision limits."""

from dataclasses import dataclass, replace
from math import isfinite
from time import process_time

from experiments import flight225
from experiments.flight_training import Frozen
from experiments.hover181 import decide
from namp.focused import Focus, FocusedUpdates


@dataclass(frozen=True)
class Budget:
    depth: int = 24
    calls: int = 8000
    cpu: float = 3.0

    def __post_init__(self):
        if not all(type(v) is int and v > 0 for v in (self.depth, self.calls)):
            raise ValueError("depth and sample budget must be positive integers")
        if self.calls < 57:
            raise ValueError("the first Flight203 decision needs 57 calibration samples")
        if not isfinite(self.cpu) or self.cpu <= 0:
            raise ValueError("CPU budget must be finite and positive")


OLD = Budget(12, 4000, 1.5)
DEEP = Budget()


def make(seed, task, cls=Frozen, *, budget=DEEP, focus=Focus(), **kwargs):
    p = flight225.make(seed, task, cls, **kwargs)
    begin = process_time()
    p.c = replace(p.c, depth=budget.depth)
    env = p.boundary.env
    env.call_budget, env.cpu_budget = budget.calls, budget.cpu
    if focus is not None:
        p.arm = "focused"
        p.focus = focus
        p.soft_policy = replace(p.soft_policy, top_k=2)
        p.updates_factory = FocusedUpdates
    p.start_cost += process_time() - begin
    return p


def plan(p):
    """Meter one frozen decision, including first-step precision calibration."""
    env = p.boundary.env
    env.begin()
    cold = 0.0 if env.steps else p.start_cost
    _, d, _, cut, cpu, _ = decide(env, p, None, None, env.cpu_budget - cold)
    calls = env.calls - env.steps - env.start_calls
    return None if cut else d, cut, calls, cpu + cold
