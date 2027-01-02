"""Reevaluate complete feedback maneuvers after joint NAMP discovery."""

from dataclasses import dataclass

import numpy as np

from .planner import Decision
from .protected import ProtectedReview
from .reserve import ReserveReview
from .rolling_recovery import Program, programs


@dataclass
class Route:
    policy: object
    state: object
    gap: float = 1.0
    event: int = 0
    steps: int = 0
    first: tuple | None = None
    nominal: object = None
    score: float = 0.0


def roll(env, g, starts, policies, winds, *, contains=None, charge=None, cache=None):
    """Deduplicate identical physical inputs before adding each path's innovation."""
    paths = [Route(f, s) for s, f in zip(starts, policies, strict=True)]
    assert len(paths) == len(winds)
    active = list(range(len(paths)))
    calls = 0
    for t in range(winds.shape[1]):
        if not active:
            break
        ids = {}
        batch = []
        actions = []
        sources = []
        for j in active:
            r = paths[j]
            u = r.policy.action(g, r.state, t)
            k = r.state.tobytes(), u
            if k not in ids:
                ids[k] = len(batch)
                batch.append(r.state)
                actions.append(u)
            sources.append(ids[k])
        if cache is None:
            n = len(batch)
            nominal = env.predict_many(batch, actions)
        else:
            # Cache only the pre-innovation state. The cache belongs to one
            # control cycle and cannot carry a previous forecast forward.
            missing = [i for k, i in ids.items() if k not in cache]
            n = len(missing)
            if n:
                fresh = env.predict_many(
                    [batch[i] for i in missing], [actions[i] for i in missing]
                )
                for i, y in zip(missing, fresh, strict=True):
                    cache[batch[i].tobytes(), actions[i]] = y
            nominal = np.asarray([cache[k] for k in ids])
        calls += n
        if charge and n:
            charge(n)
        following = nominal[sources]
        g.kick(following, winds[active, t])
        keep = []
        for j, src, state in zip(active, sources, following, strict=True):
            r = paths[j]
            if not t:
                r.first = actions[src]
                r.nominal = nominal[src]
            r.state = state
            r.steps = t + 1
            r.event = int(env.event(state))
            if contains is not None and not contains(env.feat(state)):
                r.event = -1
            r.gap = min(r.gap, g.clearance(state))
            if not r.event and r.steps < r.policy.remaining:
                keep.append(j)
            else:
                r.score = quality(r, g)
        active = keep
    return paths, calls


def quality(r, g):
    # Safe arrival dominates. Partial routes can seed another batch only.
    margin = g.margin(r.state)
    if r.event > 0:
        return 2 + r.gap + 0.1 * margin - 0.025 * r.steps
    if r.event < 0:
        return -2 + 0.03 * r.steps + 0.1 * max(-1, r.gap)
    return float(np.tanh(margin)) + 0.15 * r.gap


def refine(left, side, best):
    """Symmetric bends around the most promising measured route, with time slack."""
    if isinstance(best, Program) and best.remaining == left:
        base, lead = best.lateral, best.lead
    else:
        base, lead = (0.0,) * left, 2
    for turn, back, dt in (
        (-0.42, 0.35, 0),
        (0.42, -0.35, 0),
        (-0.25, -0.4, 1),
        (0.25, 0.4, 1),
        (0, 0, -1),
        (0, 0, 1),
    ):
        u = tuple(
            max(-2.0, min(2.0, x + (turn if 5 * i < left else back if 5 * i < 2 * left else 0)))
            for i, x in enumerate(base[:-1])
        )
        yield Program((*u, 0.0), max(0, min(left - 1, lead + dt)))
    for a in (-1.6, 1.6, side):
        u = tuple(
            a if 5 * i < left else -a * 0.7 if 5 * i < 2 * left else 0.0
            for i in range(left - 1)
        )
        yield Program((*u, 0.0), min(3, left - 1))


def continuations(g, x, left, rival):
    # The perturbed state determines the section and the turn. No proposed
    # continuation is credited for a win with a different first action.
    section = g.section(x, left)
    side = section[3] if section else 0.0
    if rival is not None:
        yield rival
    for a, lead in ((side, 2), (-1.2, 1), (1.2, 1), (0.0, 3)):
        u = tuple(a if 4 * i < left else 0.0 for i in range(left - 1))
        yield Program((*u, 0.0), min(lead, left - 1))


def pressure(env, g, candidates, late, left, **kwargs):
    winds = g.paired_wind(env.s, left, late)
    starts, tails = [], []
    for r in candidates:
        for wind in winds:
            x = r.nominal.copy()
            g.kick(x[None], wind[0])
            starts.append(x)
            tails.append(r.policy.advance())
    draws = np.tile(winds[:, 1:], (len(candidates), 1, 1))
    original, calls = roll(env, g, starts, tails, draws, **kwargs)
    sources, plans = [], []
    for j, r in enumerate(original):
        if r.event == 1:
            continue
        alt = tails[(j + 2) % 4] if len(tails) == 4 else None
        for f in dict.fromkeys(continuations(g, starts[j], left - 1, alt)):
            if f != tails[j]:
                sources.append(j)
                plans.append(f)
    successes = [0] * len(tails)
    if plans:
        extra, n = roll(env, g, [starts[k] for k in sources], plans, draws[sources], **kwargs)
        calls += n
        for j, r in zip(sources, extra, strict=True):
            successes[j] += int(r.event == 1)
    events = [r.event for r in original]
    scores = []
    for i, r in enumerate(candidates):
        support = sum(
            1 if events[k] > 0 else 0.55 if successes[k] else 0 for k in (2 * i, 2 * i + 1)
        )
        scores.append(float(r.score + 0.10 * support))
    return int(np.argmax(scores)), dict(
        events=events, reserves=successes, scores=scores, extra=len(plans), calls=calls
    )


def search(env, g, current, bias, *, allocation=None, **kwargs):
    left = env.limit - env.steps
    mean = g.means(left)
    section = g.section(env.s, left)
    side = section[3] if section else 0.0
    used = {}
    paths = []
    if getattr(allocation, "reuse", False):
        kwargs["cache"] = {}
    info = dict(bias=float(bias), calls=0, checks=0, extra=0, keep=False, pressure=None)

    def evaluate(options):
        fresh = list(dict.fromkeys(f for f in options if f not in used))
        if not fresh:
            return
        batch, n = roll(
            env,
            g,
            [env.s] * len(fresh),
            fresh,
            np.broadcast_to(mean, (len(fresh), *mean.shape)),
            **kwargs,
        )
        info["calls"] += n
        info["checks"] += len(batch)
        paths.extend(batch)
        used.update(zip(fresh, batch, strict=True))

    if current:
        evaluate([current])
        prior = paths[0]
        if (
            prior.event > 0
            and prior.gap
            >= (
                allocation.keep_gap(section, prior, left)
                if allocation
                else (0.33 if section else 0.18)
            )
            and (prior.steps < left or g.margin(prior.state) >= 0.35)
        ):
            info["keep"] = True
    if not info["keep"]:
        evaluate(programs(left, side, bias))
        best = max(paths, key=lambda r: r.score)
        if left >= 3 and (best.event <= 0 or best.gap < 0.24 or best.steps == left):
            before = len(paths)
            evaluate(refine(left, side, best.policy))
            info["extra"] = len(paths) - before
    if allocation:
        allocation.probe(paths, evaluate, info, left, side)
    hits = sorted((r for r in paths if r.event == 1), key=lambda r: -r.score)
    info.update(hits=len(hits), selected=-1, prior_hit=bool(current and paths[0].event > 0))
    if not hits:
        return None, info
    best = hits[0]
    late = best.steps == left
    if hasattr(allocation, "compare"):
        best = allocation.compare(env, g, paths, current, hits, left, info, **kwargs)
    elif not info["keep"] and left >= 3 and best.steps > 1 and (best.gap < 0.22 or late):
        rival = next((r for r in hits if r.first != best.first and r.steps > 1), None)
        candidates = [best, rival] if rival else [best]
        j, record = pressure(env, g, candidates, late and best.gap >= 0.22, left, **kwargs)
        info["pressure"] = record
        info["calls"] += record["calls"]
        best = candidates[j]
    idx = next(i for i, r in enumerate(paths) if r is best)
    info.update(
        selected=idx,
        changed=best is not hits[0],
        gap=float(best.gap),
        steps=best.steps,
        policy=best.policy.tolist(),
    )
    return best, info


class HorizonReview(ReserveReview):
    def screen(self, p):
        d = super().screen(p)
        if d is None:
            p.audit["spatial"] = [0, 0]
        return d

    def admission_order(self, planner, graph, masses):
        ranked = masses.most_common()
        if len(ranked) < 2:
            return ranked
        g, window = planner.guidance, planner.window

        def weight(item):
            point, mass = item
            progress = g.progress(window.origin, graph, point, window)
            return mass * (1 + min(2.0, progress / 0.15))

        ordered = sorted(ranked, key=weight, reverse=True)
        if ordered[0][0] != ranked[0][0]:
            log = planner.audit["spatial"]
            log[1] += 1
        return ordered

    def prioritize_faces(self, p, point, exp, order):
        order = super().prioritize_faces(p, point, exp, order)
        dx, dy, _ = p.guidance.bearing(p.boundary.env.s)
        axis = int(abs(dy) > abs(dx))
        sign = 1 if (dx, dy)[axis] > 0 else -1
        # Promote a forward face within the existing initial sample budget.
        # Only physical crossing observations may generate its outgoing edge.
        for j, face in enumerate(order):
            if face[0] == axis and face[1] == sign:
                if j >= p.focus.faces:
                    planner_slot = max(0, p.focus.faces - 1)
                    order.insert(planner_slot, order.pop(j))
                    p.audit["spatial"][0] += 1
                break
        return order

    def after_observation(self, p):
        env, g = p.boundary.env, p.guidance
        left = env.limit - env.steps
        if not p.metrics["full"] or left < 2 or p.remaining_calls(env) < 44 * left:
            return super().after_observation(p)
        if p.regions.hints:
            p.preference = (env.steps, g.direction(env.s, p.regions.hints, p.c.risk_weight))
        age = env.steps - p.preference[0]
        bias = p.preference[1] * max(0.0, 1 - age / 4)

        def charge(n):
            p.metrics["batch_launches"] += 1
            for key in ("oracle_samples", "batch_queries", "screen_calls"):
                p.metrics[key] += n

        best, log = search(
            env,
            g,
            p.feedback,
            bias,
            allocation=getattr(self, "allocation", None),
            contains=p.window.contains,
            charge=charge,
        )
        if best is None:
            p.skip_count = p.thresholds.skips
            decision = ProtectedReview.after_observation(self, p)
            p.audit["forecast"] = log
            return decision
        p.audit = {"forecast": log}
        p.regions.hints.clear()
        p.route_log = None
        p.metrics["proposed"] += 1
        p.metrics["screen_hits"] += 1
        p.metrics["early_choice"] += int(bool(getattr(best.policy, "lead", 0)))
        info = dict(
            policy=best.policy, age=0, gap=best.gap, depth=best.steps, hit=True, mode="proposed"
        )
        p.root_predictions[best.first] = p.boundary.register(best.nominal)
        return Decision(
            p.plan_root,
            env.steps,
            best.first,
            [],
            [],
            [],
            dict(screen=info, expected=best.nominal.copy()),
        )
