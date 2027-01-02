"""Share action proposals across fine search, coarse value regression and execution.

Only actions can survive execution. No simulated state, probability or hit
flag from one decision is a witness in the next decision.
"""

from dataclasses import dataclass, field
from math import isfinite, tanh

from .entry import EntryPassage
from .progress import merit
from .witness import measured_returns


def remember(planner, decision, event):
    report = decision.verification.get("continuation", {})
    route = report.get("route", ())
    planner.suffix = ()
    if not event and len(route) > 1 and route[0] == decision.action:
        planner.suffix = route[1:]
        planner.metrics["routes_saved"] += 1


class RoutePassage(EntryPassage):
    """Expose the previous next control and a new proposal before value backup."""

    def __init__(self):
        super().__init__()
        self.early = None
        self.rechecked = set()
        self.confirmed = False
        self.checked_prefix = False
        self.suffix_calls = 0
        self.bends = {}

    def previous(self, p):
        return p.suffix

    def replay_length(self, p):
        return len(p.suffix)

    def replay_control(self, p, handle, index):
        return p.suffix[index]

    def proposals(self, p):
        sim = p.boundary
        env = sim.env
        x = sim.state(p.plan_root)
        left = min(p.c.depth, env.limit - env.steps)
        self.times = p.guidance.horizons(x, left)
        self.guides = {h: p.guidance.control(x, h) for h in self.times}
        first = list(self.previous(p)[:1]) + [self.guides[self.times[0]]]
        self.early = tuple(a for a in dict.fromkeys(first) if a not in p.actions)
        if p.diverse and left >= 5:
            self.bends = {side: p.guidance.control(x, left, side) for side in (-1, 1)}
        pool = dict.fromkeys(
            [*first, *self.guides.values(), *self.bends.values(), *p.original_controls]
        )
        p.partial_controls = tuple(a for a in pool if a not in p.actions)[
            : len(p.original_controls)
        ]

    def representatives(self, p, source):
        rows = super().representatives(p, source)
        if source == p.plan_root:
            if self.early is None:
                self.proposals(p)
            known = {r.action for r in rows}
            for a in self.early:
                if (
                    a not in known
                    and a != p.root_target
                    and (a in p.root_predictions or p.remaining_calls(p.boundary.env) > 0)
                ):
                    rows.append(self.row(p, source, a))
            if not self.checked_prefix:
                self.checked_prefix = True
                self.confirmed = self.check_prefix(p)
        return rows

    def check_prefix(self, p):
        """Only a fresh rollout from this real root can conserve coarse work."""
        sim = p.boundary
        env = sim.env
        length = self.replay_length(p)
        previous = self.previous(p)
        if not previous or length > min(p.c.depth, env.limit - env.steps):
            return False
        handle = p.root_predictions.get(previous[0])
        if handle is None:
            return False
        p.metrics["suffix_offered"] += 1
        for i in range(length):
            if i:
                if p.remaining_calls(env) < 1 or self.suffix_calls >= p.tail_cap:
                    break
                a = self.replay_control(p, handle, i)
                key = handle, a
                if key not in self.targets:
                    before = p.metrics["continuous_calls"]
                    self.predict(p, handle, [a])
                    cost = p.metrics["continuous_calls"] - before
                    p.metrics["continuous_calls"] -= cost
                    p.metrics["review_calls"] += cost
                    self.suffix_calls += cost
                    self.rechecked.add(key)
                handle = self.targets[key]
            if sim.event(handle) < 0 or not p.window.contains(env.feat(sim.state(handle))):
                return False
            if sim.event(handle) > 0:
                p.metrics["suffix_valid"] += 1
                return True
        return False

    def partition_model(self, planner, lower, exp):
        # A real continuous witness lets each coarse graph check only its
        # immediate neighborhood. A broken suffix restores the full search.
        self.local_left = 3
        if self.confirmed:
            planner.metrics["local_graphs"] += 1
        return super().partition_model(planner, lower, exp)

    def expand(self, planner, weight, *, fine):
        if not fine and self.confirmed and (self.local_left <= 0 or weight < 0.05):
            planner.metrics["bounded_faces"] += 1
            return False
        return super().expand(planner, weight, fine=fine)

    def admitted_rows(self, planner, graph, edges, point, exp):
        self.local_left -= 1
        return super().admitted_rows(planner, graph, edges, point, exp)

    def admit_fine(self, p, active, graph, chain, edges):
        if len(chain.layers) >= p.boundary.env.limit - p.boundary.env.steps:
            return {}
        start = len(active)
        added = super().admit_fine(p, active, graph, chain, edges)
        left = min(p.c.depth, p.boundary.env.limit - p.boundary.env.steps) - len(chain.layers)
        if left > 0:
            for h in active[start:]:
                if h in self.blocks or h not in self.options:
                    continue
                options = self.options[h]
                x = p.boundary.state(h)
                proposal = p.guidance.control(x, p.guidance.horizons(x, left)[0])
                if proposal not in options:
                    # Retain idle and all but one of the initial shortlist.
                    slot = next(i for i in reversed(range(len(options))) if any(options[i]))
                    options[slot] = proposal
                    p.metrics["fine_guides"] += 1
        return added


@dataclass
class Trial:
    index: int
    horizon: int
    source: str
    fixed: tuple = ()
    path: list = field(default_factory=list)
    state: object = None
    handle: object = None
    hit: bool = False
    failed: bool = False
    side: int = 0
    clearance: float = float("inf")

    def control(self, guidance):
        if self.fixed:
            return self.fixed[len(self.path)]
        remaining = self.horizon - len(self.path)
        if self.side and 4 * len(self.path) < self.horizon:
            return guidance.control(self.state, remaining, self.side)
        return guidance.control(self.state, remaining)


def _trials(p, rows, scores, chosen, safe, left, proof):
    """One slot for the shifted suffix, several arrival times and NAMP winners."""
    ids = {rows[j].action: j for j in safe}
    result = []
    previous = p.increment.previous(p)
    if previous and len(previous) <= left and previous[0] in ids:
        result.append(Trial(ids[previous[0]], len(previous), "suffix", previous))
    times = p.increment.times
    for h in times[: 4 - len(p.increment.bends)]:
        a = p.increment.guides[h]
        if a in ids:
            result.append(Trial(ids[a], h, "guide"))
    for side, a in p.increment.bends.items():
        if a in ids:
            result.append(Trial(ids[a], left, "bend", side=side))
    ranked = sorted(
        safe,
        key=lambda j: (scores[j] if isfinite(scores[j]) else -float("inf"), j == chosen),
        reverse=True,
    )
    # Keep the best measured chain, retaining its exact action sequence.
    eligible = [j for j in ranked if rows[j].action in proof]
    if eligible:
        j = min(eligible, key=lambda j: len(proof[rows[j].action]))
        path = proof[rows[j].action]
        result.append(Trial(j, len(path), "chain", path))
    for j in dict.fromkeys([chosen, *ranked]):
        if len(result) >= 7:
            break
        if j in safe and not any(
            t.index == j and not t.fixed and t.horizon == times[0] for t in result
        ):
            result.append(Trial(j, times[0], "ranked"))
    for trial in result:
        trial.path = [rows[trial.index].action]
        trial.handle = safe[trial.index]
        trial.state = p.boundary.state(trial.handle)
    return result


def _evaluate(p, trials, report):
    env = p.boundary.env
    stats = p.metrics
    targets = p.increment.targets
    live = list(trials)
    clearance = getattr(p.guidance, "clearance", None)
    if clearance:
        for trial in trials:
            trial.clearance = clearance(trial.state)
    # At most seven fresh paths and 15 controls per tail on Flight203.
    # A row-cache path must always be resolved from exact handles.
    while live:
        batch = {}
        for trial in live:
            if len(trial.path) >= trial.horizon:
                continue
            a = trial.control(p.guidance)
            batch.setdefault((*trial.path, a), []).append(trial)
        if not batch:
            break
        pending = []
        outcomes = {}
        for path, group in batch.items():
            key = group[0].handle, path[-1]
            if key in targets:
                h = targets[key]
                outcomes[path] = (p.boundary.state(h), h)
                if key not in p.increment.rechecked:
                    stats["review_reused"] += 1
            else:
                if any(t.source == "chain" for t in group):
                    raise AssertionError("lost exact fine-chain witness")
                pending.append(path)
        if len(pending) > min(p.remaining_calls(env), p.tail_cap - report["calls"]):
            stats["tail_cuts"] += 1
            break
        if pending:
            states = env.predict_many(
                [batch[k][0].state for k in pending], [k[-1] for k in pending]
            )
            for path, state in zip(pending, states, strict=True):
                outcomes[path] = (state, None)
            report["calls"] += len(pending)
            stats["batch_launches"] += 1
            for k in ("batch_queries", "oracle_samples", "review_calls"):
                stats[k] += len(pending)
        live = []
        for path, group in batch.items():
            state, h = outcomes[path]
            event = env.event(state)
            if event < 0 or not p.window.contains(env.feat(state)):
                for trial in group:
                    trial.failed = event < 0
                stats["review_window_stops"] += int(event >= 0)
                continue
            gap = clearance(state) if clearance else float("inf")
            for trial in group:
                trial.clearance = min(trial.clearance, gap)
                trial.path.append(path[-1])
                trial.state, trial.handle = state, h
                trial.hit = event == 1
                if not trial.hit:
                    live.append(trial)


def review(p, graph, scores, chosen):
    sim = p.boundary
    env = sim.env
    stats = p.metrics
    rows = graph.rows[graph.root]
    left = min(p.c.depth, env.limit - env.steps)
    report = dict(original=rows[chosen].action, calls=p.increment.suffix_calls)
    safe = {}
    immediate = []
    for j, r in enumerate(rows):
        h = p.root_predictions[r.action]
        if sim.event(h) == 1:
            immediate.append(j)
        elif sim.event(h) == 0 and p.window.contains(env.feat(sim.state(h))):
            safe[j] = h

    def q(j):
        return float(scores[j]) if isfinite(scores[j]) and not rows[j].stopped else 0.0

    def finish(j):
        stats["review_changes"] += int(chosen != j)
        stats["partial_chosen"] += int(rows[j].action in p.partial_controls)
        stats["stopped_chosen"] += int(rows[j].stopped)
        stats["avoided_failure"] += int(sim.event(p.root_predictions[rows[chosen].action]) < 0)
        return j, report

    if immediate:
        stats["witness_decisions"] += 1
        report["witness"] = p.layer_decay
        return finish(max(immediate, key=lambda j: (q(j), j == chosen)))
    if not safe:
        allowed = [
            j for j, r in enumerate(rows) if sim.event(p.root_predictions[r.action]) >= 0
        ]
        stats["no_safe_control"] += int(not allowed)
        stats["physical_fallbacks"] += 1
        return finish(max(allowed, key=q, default=chosen))
    proof = {}
    measured_returns(
        p.plan_root,
        p.row_cache,
        p.increment.targets,
        sim.event,
        p.layer_decay,
        left,
        routes=proof,
    )
    report["measured"] = len(proof)
    trials = _trials(p, rows, scores, chosen, safe, left, proof)
    _evaluate(p, trials, report)
    repair = getattr(p.increment, "repair", None)
    if repair is not None:
        trials.extend(repair(p, rows, safe, trials, left))
    hits = [t for t in trials if t.hit]
    if hits:
        # A shallow touch is less robust than a slight delay with more margin.
        # Near ties favor the verified remaining controls of the previous plan.
        def value(t):
            return (
                p.layer_decay ** len(t.path) * (0.8 + 0.2 * p.guidance.margin(t.state))
                + p.review_weight * tanh(q(t.index))
                + (1 - p.layer_decay) * (t.source == "suffix")
            )

        select = getattr(p.increment, "select_hit", None)
        best = select(p, hits, q, report) if select else max(hits, key=value)
        report["route"] = tuple(best.path)
        report["witness"] = p.layer_decay ** len(best.path)
        stats["witness_decisions"] += 1
        stats["suffix_kept"] += int(best.source == "suffix")
        stats["chain_kept"] += int(best.source == "chain")
    else:
        # Incomplete paths have no hit credit. Rank the last safe position
        # jointly with the risk-adjusted backed-up score of its root action.
        viable = [t for t in trials if not t.failed] or trials
        approach = getattr(p.increment, "select_approach", None)
        if approach:
            best = approach(p, viable, q, report)
        else:
            best = max(
                viable, key=lambda t: merit(p, t.state) + p.review_weight * tanh(q(t.index))
            )
    report.update(source=best.source, depth=len(best.path))
    stats["bend_selected"] += int(best.source == "bend")
    stats["guide_selected"] += int(best.source == "guide")
    stats["ranked_selected"] += int(best.source == "ranked")
    return finish(best.index)
