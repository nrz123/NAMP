"""Empirical holding times on the fixed-grid joint passage graph."""

from collections import Counter, defaultdict
from math import log

import numpy as np

from .entry import EntryPassage, exits
from .graph import event_of
from .interface import action_row
from .progress import merit

# Integer duration keys keep the discrete LawView contract. One physical
# control is one tick on the fine graph and TICKS on every clocked coarse graph.
TICKS = 96


def tick(time, substeps):
    return int(round(TICKS * time / substeps))


def distribution(row, clock, observations):
    """Split live mass by measured time without changing any destination marginal.

    A source cell supplies at most its incoming share, divided uniformly
    among matching controls. Missing shares keep one control period.
    """
    hist = Counter()
    for share, times in observations:
        if times and share > 0:
            part = share / len(times)
            for duration in times:
                hist[duration] += part
    covered = sum(hist.values())
    if covered > 1 + 1e-10 or any(t < 1 for t in hist):
        raise ValueError("invalid residence evidence")
    if covered < 1 - 1e-12:
        hist[TICKS] += 1 - covered
    law = {}
    for (label, duration), prob in row.prob.items():
        if duration != 1:
            raise ValueError("expected an unclocked face row")
        if event_of(label) is None:
            for t, fraction in hist.items():
                law[label, t] = prob * fraction
        else:
            law[label, TICKS] = prob
    return action_row(row.action, law, clock, samples=row.samples)


class ClockPassage(EntryPassage):
    """Estimate time inside the current cell from the preceding physical path."""

    def __init__(self):
        super().__init__()
        self.arrival_times = {}
        self.root_cache = {}
        self.extensions = 0

    def model(self, planner, *args, **kwargs):
        graph = super().model(planner, *args, **kwargs)
        if graph.source_exp is not None:
            # combine(), value backup and second moments must agree.
            graph.tick_decay = graph.decay = planner.tick_decay
        return graph

    def extend(self, planner, state, limits):
        """One neutral continuation of an observed landing, never a new face draw."""
        env = planner.boundary.env
        if (
            self.extensions >= planner.clock_cap
            or env.limit - env.steps < 2
            or self.allowance(planner) < 1
        ):
            return None
        stats = planner.metrics
        self.extensions += 1
        stats["clock_extensions"] += 1
        before = stats["face_calls"]
        idle = (0.0,) * len(planner.actions[0])
        paths = planner.paths.fetch([state], (idle,), stats)[0]
        stats["clock_calls"] += stats["face_calls"] - before
        events = env.path_events(paths)
        full = np.concatenate([state[None, None, :], paths], axis=1)
        trace = []
        exits(full, events, *limits, timing=trace)
        if trace and trace[0][1] == 0 and trace[0][2] is not None:
            stats["extended_exits"] += 1
            return trace[0][2:]
        return None

    def routes_from(self, planner, source, point, exp):
        key = source, point, exp
        if key in self.routes:
            return self.routes[key]
        cells = self.sources.get(key, ())
        routes, arrivals = [], []
        if cells:
            w = planner.window
            limits = (*planner.regions.view(exp).bounds(point), w.origin, w.rules.radii)
            stats = planner.metrics
            for cell in cells:
                paths, events = self.probes[cell]
                steps = events.shape[1]
                trace = []
                _, unknown = exits(paths, events, *limits, timing=trace)
                entries = []
                times = defaultdict(list)
                continued = False
                for i, begin, end, face in trace:
                    arrival = max(1, tick(begin, steps))
                    entries.append(arrival)
                    if end is None:
                        # Censored at a control boundary. Sample at most
                        # one neutral continuation per incoming source cell.
                        if continued:
                            continue
                        continued = True
                        extra = self.extend(planner, paths[i, -1], limits)
                        if extra is None:
                            continue
                        delay, face = extra
                        end = steps + delay
                    dwell = max(1, tick(end, steps) - arrival)
                    times[face].append(dwell)
                    stats["timed_passages"] += 1
                    stats["long_passages"] += int(dwell > TICKS)
                arrivals.append(entries)
                routes.append((dict(times), unknown))
                stats["entry_draws"] += 1
                stats["known_exits"] += int(bool(times))
        self.routes[key] = routes
        self.arrival_times[key] = arrivals
        return routes

    def timed(self, planner, row, observations):
        result = distribution(row, planner.tick_decay, observations)
        if row.action[0] == "face":
            stats = planner.metrics
            stats["clock_rows"] += 1
            durations = [
                t for (lab, t), p in result.prob.items() if p > 0 and event_of(lab) is None
            ]
            stats["variable_rows"] += int(any(t != TICKS for t in durations))
            stats["mixed_rows"] += int(len(durations) > 1)
            stats["slow_rows"] += int(any(t > TICKS for t in durations))
        return result

    def root_rows(self, planner, point, exp):
        # The first hop starts at the source sample, not the previous face.
        key = point, exp
        if key not in self.root_cache:
            result = []
            for row in self.rows_at(planner, point, exp):
                observations = []
                if row.action[0] == "face":
                    _, axis, sign, n, _ = row.action
                    dest = list(point)
                    dest[axis] += sign
                    route = point, tuple(dest), exp
                    self.routes_from(planner, *route)
                    observations = [(1 / n, ts) for ts in self.arrival_times[route]]
                result.append(self.timed(planner, row, observations))
            self.root_cache[key] = result
        return self.root_cache[key]

    def admitted_rows(self, planner, graph, edges, point, exp):
        rows = self.rows_at(planner, point, exp)
        if rows[0].action[0] != "face":
            return [self.timed(planner, r, ()) for r in rows]
        evidence = self.incoming(planner, graph, edges, point, exp)
        revised = self.condition(planner, rows, evidence)
        return [
            self.timed(
                planner,
                r,
                ((share, times.get(r.action[1:3], ())) for share, times, _ in evidence),
            )
            for r in revised
        ]


def opportunity(values, log_decay):
    """Compare the endpoint with completed local peaks, not the initial retreat.

    If the only change so far is moving away (e.g. reverse starts), retain
    the long lookahead that can distinguish braking from further retreat.
    """
    depth = len(values)
    candidates = [(values[-1] + depth * log_decay, depth)]
    for i in range(1, depth - 1):
        if values[i - 1] < values[i] and values[i] >= values[i + 1] and values[i] > values[0]:
            candidates.append((values[i] + (i + 1) * log_decay, i + 1))
    return max(candidates)


def rank_path(planner, rows, scores, active, history, tie, report):
    """Only equally long, still viable tails take part. Never assert a goal."""
    decay = log(planner.layer_decay)
    ranks = {}
    terminal = {}
    for j in active:
        q = 0.0 if rows[j].stopped or not np.isfinite(scores[j]) else float(scores[j])
        correction = planner.review_weight * q
        values = [merit(planner, states[j]) for states in history]
        best, t = opportunity(values, decay)
        ranks[j] = (best + correction, t)
        terminal[j] = values[-1] + correction
    pick = max(active, key=lambda j: (ranks[j][0], tie(j)))
    baseline = max(active, key=lambda j: (terminal[j], tie(j)))
    report["best_step"] = ranks[pick][1]
    planner.metrics["peak_selected"] += int(ranks[pick][1] < len(history))
    planner.metrics["peak_changes"] += int(pick != baseline)
    return pick
