"""Matched root decisions on a common full NAMP search, with a second value readout."""

from collections import Counter
from copy import copy
from functools import partial
from math import isfinite
from time import process_time_ns

from experiments import flight236
from experiments.flight_training import Frozen
from namp.continuity import review
from namp.deadline import GuardedPassage
from namp.entry import EntryField, EntryView
from namp.joint_fast import JointReads, NeighborWindow, SparseFaces, SparseFine
from namp.policy import root_missing

ARMS = ("original", "optimized", "local")


def on_view(g, view):
    """Use the same transition rows, not a second forward search."""
    other = copy(g)
    other.store = other.regions = view
    other.variance = view.variances
    return other


class TimedLayer:
    def backup_layer(self, graph, mass, cfg, decay):
        start = process_time_ns()
        super().backup_layer(graph, mass, cfg, decay)
        clock = self.field.clock
        clock["backup_ns"] += process_time_ns() - start
        if graph.source_exp is None:
            # Fine updates keep their own history, including variance, priors
            # and terminal rules. No coarse writes reach this second bank.
            start = process_time_ns()
            local = self.field.local.view(graph.exp)
            local.backup_layer(on_view(graph, local), mass, cfg, decay)
            clock["shadow_ns"] += process_time_ns() - start


class OriginalView(TimedLayer, EntryView):
    pass


class OptimizedView(TimedLayer, JointReads):
    pass


class MeasuredField(EntryField):
    def __init__(self, *args, optimized, **kwargs):
        self.view_type = OptimizedView if optimized else OriginalView
        super().__init__(*args, **kwargs)
        self.local = EntryField(*args, **kwargs)
        self.clock = Counter()

    def release_queries(self):
        super().release_queries()
        self.local.release_queries()

    def finish_action(self, *, periodic=False):
        self.local.finish_action(periodic=periodic)
        return super().finish_action(periodic=periodic)


class Matched(GuardedPassage):
    def partition_model(self, planner, lower, exp):
        start = process_time_ns()
        result = super().partition_model(planner, lower, exp)
        planner.regions.clock["build_ns"] += process_time_ns() - start
        return result

    def choose_twice(self, method, p, trials, q, report):
        # Both selectors see the same Trial objects, support votes, feasibility,
        # schedule and inherited control. Keep diagnostics of only the active one.
        outcomes = {}
        for use_local in (not p.use_local, p.use_local):
            r = report if use_local == p.use_local else report.copy()
            metrics = p.metrics
            if r is not report:
                p.metrics = metrics.copy()
            try:
                best = method(p, trials, self.local_q if use_local else q, r)
            finally:
                p.metrics = metrics
            outcomes[use_local] = next(i for i, t in enumerate(trials) if t is best)
        p.comparison.update(
            trials=tuple(
                (
                    t.index,
                    t.source,
                    t.horizon,
                    tuple(t.path),
                    t.side,
                    t.hit,
                    t.failed,
                    t.clearance,
                )
                for t in trials
            ),
            full_trial=outcomes[False],
            local_trial=outcomes[True],
            full_index=trials[outcomes[False]].index,
            local_index=trials[outcomes[True]].index,
        )
        return trials[outcomes[p.use_local]]

    def select_hit(self, p, hits, q, report):
        return self.choose_twice(super().select_hit, p, hits, q, report)

    def select_approach(self, p, trials, q, report):
        return self.choose_twice(super().select_approach, p, trials, q, report)


class Optimized(Matched):
    model_type = SparseFine
    coarse_model_type = SparseFaces


def matched_review(p, graph, scores, chosen):
    # Limit the intervention to the final score on an identical option set.
    # In particular the top-k review shortlist is always built by full NAMP.
    env = p.boundary.env
    calls = env.calls
    start = process_time_ns()
    rows = graph.rows[graph.root]
    shadow = on_view(graph, p.regions.local.view(graph.exp))
    local, _ = p._root_scores(shadow, root_missing(shadow))
    assert env.calls == calls

    def score(a, j):
        return float(a[j]) if isfinite(a[j]) and not rows[j].stopped else 0.0

    p.increment.local_q = partial(score, local)
    assert not p.c.verify_unknown
    eligible = [
        j
        for j, r in enumerate(rows)
        if not r.stopped and p.boundary.event(p.root_predictions[r.action]) >= 0
    ]

    def rank(a):
        return max(eligible, key=lambda j: score(a, j), default=chosen)

    p.comparison = dict(
        roots=tuple(r.action for r in rows),
        full_q=tuple(map(float, scores)),
        local_q=tuple(map(float, local)),
        full_rank=rank(scores),
        local_rank=rank(local),
        trials=(),
        full_trial=-1,
        local_trial=-1,
    )
    p.regions.clock["shadow_ns"] += process_time_ns() - start
    j, report = review(p, graph, scores, chosen)
    c = p.comparison
    if "full_index" not in c:
        # Immediate goal and no safe successor have no multi-step trials.
        events = [p.boundary.event(p.root_predictions[r.action]) for r in rows]
        immediate = [k for k, e in enumerate(events) if e == 1]
        allowed = [k for k, e in enumerate(events) if e >= 0]

        def fallback(a):
            if immediate:
                return max(immediate, key=lambda k: (score(a, k), k == chosen))
            return max(allowed, key=lambda k: score(a, k), default=chosen)

        assert j == fallback(scores)
        c.update(full_index=j, local_index=fallback(local))
        if p.use_local:
            j = c["local_index"]
    assert j == c["local_index" if p.use_local else "full_index"]
    return j, report


def make(seed, env, arm, cls=Frozen):
    if arm not in ARMS:
        raise ValueError(arm)
    p = flight236.make(seed, env, cls, guarded=True)
    start = process_time_ns()
    p.use_local = arm == "local"
    p.comparison = None
    fast = arm != "original"
    p.memory.field_type = partial(
        MeasuredField,
        optimized=fast,
        whole_goal=env.whole_goal,
        unknown_variance=p.c.unknown_std**2,
    )
    if fast:
        p.window_type = NeighborWindow
    p.updates_factory = Optimized if fast else Matched
    p.review_action = matched_review
    p.start_cost += (process_time_ns() - start) * 1e-9
    return p


class FastField(EntryField):
    view_type = JointReads


class FastPassage(GuardedPassage):
    model_type = SparseFine
    coarse_model_type = SparseFaces


def fast(seed, env, cls=Frozen):
    """Ordinary full NAMP with no shadow bank, audit selection or timer hooks."""
    p = flight236.make(seed, env, cls, guarded=True)
    start = process_time_ns()
    p.memory.field_type = partial(
        FastField, whole_goal=env.whole_goal, unknown_variance=p.c.unknown_std**2
    )
    p.window_type = NeighborWindow
    p.updates_factory = FastPassage
    p.start_cost += (process_time_ns() - start) * 1e-9
    return p
