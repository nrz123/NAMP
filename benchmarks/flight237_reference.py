"""Receding-horizon policies. Vary forecast length and information separately."""

from time import process_time

from numpy.linalg import norm

from benchmarks.flight235_reference import select
from benchmarks.flight236_reference import reserve
from experiments.flight203 import Limited
from namp.deadline import departures, guarded_recovery
from scenarios.flight_guidance import RouteGuidance


def expanded(guidance, state, left):
    yield from departures(guidance, state, left)
    if left >= 2:
        yield from guarded_recovery(left, (-1, 1))


def control(scene, cls, seed, task, arm):
    if arm == "reserve":
        yield from reserve(scene, cls, seed, task)
        return
    if arm not in ("short2", "short4", "short6", "delay2", "delay4", "pool"):
        raise ValueError(arm)
    horizon = int(arm[-1]) if arm.startswith("short") else None
    delay = int(arm[-1]) if arm.startswith("delay") else 0
    policies = expanded if arm == "pool" else departures
    env = cls(seed, task)
    env.call_budget = 8000
    prior = None
    for step in range(env.limit):
        start = process_time()
        if step == 0 and delay:
            unseen = Limited(seed, task)
            unseen.call_budget = 8000
        if step < delay:
            # Observe the real state, including wind already experienced. No
            # second executed transition. Neither score nor event sees the wall.
            model = unseen
            model.s, model.steps = env.s.copy(), env.steps
        else:
            model = env
        model.begin()
        before = model.calls
        if step == 0 or step == delay:
            guidance = RouteGuidance(model)
        plan = select(model, guidance, prior, policies, horizon=horizon)
        u = plan.action(guidance, env.s)
        prior = plan.advance()
        cpu = process_time() - start
        calls = model.calls - before
        assert 0 < calls <= (17 if arm == "pool" else 4) * min(horizon or 16, 16 - step)
        assert cpu <= 3.0
        env.step(u)
        event = env.event(env.s)
        yield dict(
            scene=scene,
            seed=seed,
            task=task,
            arm=arm,
            step=env.steps,
            calls=calls,
            cpu=round(cpu, 8),
            cut="",
            event=event,
            height=round(float(env.s[2]), 6),
            distance=round(float(norm(env.s[:3] - env.goal)), 6),
            action=" ".join(map(str, u)),
            post_hit=int(env.clearance(env.s) <= 0),
        )
        if event:
            break
