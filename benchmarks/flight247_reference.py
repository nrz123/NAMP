"""A separate receding-horizon cross-entropy controller over feedback maneuvers."""

from time import process_time

import numpy as np

from scenarios.flight_guidance import LocalClearance

POPULATION = 24
ROUNDS = 2


def control(g, state, left, plan, step):
    # Three successive turn strengths, then return to the goal bearing.
    stage = min(3, (step * 5) // left)
    side = plan[stage] if stage < 3 and left - step > 1 else 0
    return g.control(state, max(1, left - step - int(round(plan[3]))), side, tilt_limit=0.48)


def scores(env, g, plans, left):
    states = np.repeat(env.s[None], len(plans), axis=0)
    active = np.arange(len(plans))
    gap = np.ones(len(plans))
    rank = np.zeros(len(plans))
    for j in range(left):
        actions = [control(g, states[i], left, plans[i], j) for i in active]
        states[active] = env.predict_many(states[active], actions)
        live = []
        for i in active:
            x = states[i]
            event = env.event(x)
            gap[i] = min(gap[i], g.clearance(x))
            if not event and j + 1 < left:
                live.append(i)
                continue
            if event > 0:
                rank[i] = 2 + gap[i] + 0.1 * g.margin(x) - 0.025 * (j + 1)
            elif event < 0:
                rank[i] = -2 + 0.03 * j + 0.1 * max(-1.0, gap[i])
            else:
                rank[i] = np.tanh(g.margin(x)) + 0.15 * gap[i]
        if not live:
            break
        active = np.asarray(live)
    return rank


def optimize(env, g, prior, rng, population=POPULATION, *, evaluate=scores, rounds=ROUNDS):
    if population < 8 or population % 4:
        raise ValueError("need at least eight candidates in groups of four")
    left = env.limit - env.steps
    lead = min(3, left - 1)
    mu = np.array([0.0, 0.0, 0.0, min(2, lead)])
    sd = np.array([1.0, 0.9, 0.6, 1.0])
    best, value = prior, -np.inf
    if rounds < 1:
        raise ValueError("at least one prediction round is required")
    for j in range(rounds):
        plans = rng.normal(mu, sd, (population, 4))
        plans[0] = mu
        plans[1] = best if best is not None else (0, 0, 0, 0)
        if not j:
            for i, side in enumerate((-1, 1)):
                plans[2 + i] = (side, side, 0, 2)
                plans[4 + i] = (0.5 * side, 0, 0, 1)
                plans[6 + i] = (1.7 * side, side, -side, 2)
        plans = np.clip(plans, [-2, -2, -2, 0], [2, 2, 2, lead])
        y = evaluate(env, g, plans, left)
        order = np.argsort(-y, kind="stable")
        if y[order[0]] > value:
            best, value = plans[order[0]], y[order[0]]
        elite = plans[order[: population // 4]]
        mu, sd = elite.mean(axis=0), np.maximum(0.12, elite.std(axis=0))
    return control(g, env.s, left, best, 0), best


def cem(scene, cls, seed, task, population=POPULATION):
    env = cls(seed, task)
    env.call_budget = 8000
    last = None
    for step in range(env.limit):
        env.begin()
        start = process_time()
        if not step:
            rng = np.random.default_rng(seed + 4700000)
            g = LocalClearance(env)
        u, last = optimize(env, g, last, rng, population)
        cpu = process_time() - start
        calls = env.calls - env.steps - env.start_calls
        assert calls <= population * ROUNDS * (env.limit - step) <= env.call_budget
        row = dict(
            scene=scene,
            seed=seed,
            task=task,
            arm="CEM" if population == POPULATION else f"CEM{population}",
            step=step + 1,
            calls=calls,
            cpu=round(cpu, 8),
            cut="",
        )
        if cpu > 3.0:
            yield dict(row, cut="cpu")
            return
        env.step(u)
        event = env.event(env.s)
        yield dict(
            row,
            event=event,
            height=round(float(env.s[2]), 6),
            distance=round(float(np.linalg.norm(env.s[:3] - env.goal)), 6),
            action=" ".join(map(str, u)),
            post_hit=int(env.clearance(env.s) <= 0),
        )
        if event:
            return
