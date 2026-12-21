"""独立对照不用未来冲击。完整枚举只读一步名义模型，离线标签只供评价。"""

import argparse
from pathlib import Path
from statistics import mean

from experiments.clock179 import ARCHIVE, NEW
from scenarios.shocks import Buffer

from .flight_trials import verify_csv
from .learning import exact
from .return_trace import loss, optimal


def recede(env, budget):
    start = env.calls
    root = tuple(env.s)
    wave = {root: None}
    layers = []
    while wave and len(layers) < env.limit - env.steps:
        if env.calls - start + len(wave) * len(env.actions) > budget:
            break
        edges = {}
        lower = {}
        for s in wave:
            edges[s] = []
            for a in env.actions:
                y = tuple(env.predict(s, a))
                event = env.event(y)
                reward = event or env.waypoint_reward(y)
                edges[s].append((y, reward))
                if not event:
                    lower[y] = None
        layers.append(edges)
        wave = lower
    assert layers and 0 < env.calls - start <= budget
    values = {}
    for edges in reversed(layers):
        q = {
            s: [env.gamma * (reward + values.get(y, 0.0)) for y, reward in rows]
            for s, rows in edges.items()
        }
        values = {s: max(scores) for s, scores in q.items()}
    return q[root].index(max(q[root])), len(layers), env.calls - start


def trial(c, cap, truth):
    e = Buffer(c)
    steps = []
    while e.steps < e.limit and not e.event(e.s):
        s = tuple(e.s)
        if cap:
            j, depth, paid = recede(e, cap)
        else:
            j = int(truth[s].argmax())
            depth = e.limit - e.steps
            paid = 0
        y = e.step(e.actions[j])
        reward = e.event(y) or e.waypoint_reward(y)
        steps.append(
            dict(
                case=c,
                arm=str(cap) if cap else "oracle",
                step=e.steps,
                x=s[0],
                y=s[1],
                action=j,
                depth=depth,
                calls=paid,
                hit=optimal(truth[s], j),
                regret=loss(truth[s], j),
                discounted=e.gamma**e.steps * reward,
            )
        )
    assert sum(r["calls"] for r in steps) == e.calls - e.steps
    return steps, dict(
        case=c,
        arm=steps[0]["arm"],
        success=int(not e.event(e.s)),
        steps=e.steps,
        discounted=sum(r["discounted"] for r in steps),
        peak=max(r["calls"] for r in steps),
    )


def audit(folder, pack):
    truth = exact()
    decisions = []
    episodes = []
    summary = []
    for budget in (500, 4000, 0):
        rows = []
        runs = []
        for c in NEW:
            steps, r = trial(c, budget, truth)
            rows.extend(steps)
            runs.append(r)
        episodes.extend(runs)
        decisions.extend(rows)
        summary.append(
            dict(
                arm=runs[0]["arm"],
                n=len(runs),
                ok=sum(r["success"] for r in runs),
                discounted=mean(r["discounted"] for r in runs),
                peak=max(r["peak"] for r in runs),
                **{k: mean(r[k] for r in rows) for k in ("depth", "calls", "hit", "regret")},
            )
        )
    for k, data in [
        ("controls", summary),
        ("control_episodes", episodes),
        ("control_steps", decisions),
    ]:
        verify_csv(folder, k, data, pack)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    audit(**vars(parser.parse_args()))
