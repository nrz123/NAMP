"""Replan over three basic policies and the incumbent each step. No grid or tree."""

from time import process_time

from numpy.linalg import norm

from experiments.flight203 import Limited
from namp.adaptive_routes import basic_policies
from scenarios.flight_guidance import RouteGuidance


def select(env, guidance, prior, policies=basic_policies, *, horizon=None):
    """Limit evaluation only. Preserve the deadlines used to generate each control."""
    if horizon is not None and (type(horizon) is not int or horizon < 1):
        raise ValueError("horizon must be a positive integer")
    choices = list(policies(guidance, env.s, env.limit - env.steps))
    if prior is not None:
        choices.insert(0, prior)
    scored = []
    for policy in dict.fromkeys(choices):
        x = env.s.copy()
        margin = 1.0
        depth = policy.remaining if horizon is None else min(horizon, policy.remaining)
        for i in range(depth):
            x = env.predict(x, policy.action(guidance, x, i))
            margin = min(margin, guidance.clearance(x))
            event = env.event(x)
            if event:
                break
        # Prefer an existing feasible policy. When no hit is predicted, prefer a
        # surviving approach and then the one ending closest to the target.
        score = (
            event,
            event > 0 and policy == prior,
            -(i + 1) if event > 0 else -float(norm(x[:3] - env.goal)),
            margin,
        )
        scored.append((score, policy))
    return max(scored, key=lambda pair: pair[0])[1]


def rolling(scene, cls, seed, task, *, policies=basic_policies, arm="rolling"):
    env = cls(seed, task)
    env.call_budget = 8000
    prior = None
    for step in range(env.limit):
        env.begin()
        start = process_time()
        if not step:
            guidance = RouteGuidance(env)
        plan = select(env, guidance, prior, policies)
        u = plan.action(guidance, env.s)
        prior = plan.advance()
        cpu = process_time() - start
        calls = env.calls - env.steps - env.start_calls
        assert 0 < calls <= 4 * (env.limit - step) and cpu <= 3.0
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
            post_hit=int(cls is not Limited and env.clearance(env.s) <= 0),
        )
        if event:
            break
