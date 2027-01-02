"""Allocate the discovery graph from measured routes without skipping C + PUCT."""

from .deadline import guarded_recovery
from .protected import allocation
from .rolling_recovery import RollingRecovery, merit, programs


def arrival_score(n, gap, margin, left):
    """Past a safe minimum, trade extra clearance for usable arrival slack."""
    # The current flight may be disturbed once per remaining control.
    excess = max(0.0, gap - 0.28)
    late = max(0, 2 - (left - n)) * (1 - margin)
    return merit(n, gap, margin, left) - 0.8 * excess - 0.065 * late


def resolution(rows):
    """Return a coarse level count, fine admission depth and nonroot nodes per coarse graph."""
    if any(g >= 0.12 and (s >= 1 or m >= 0.35) for g, s, m in rows):
        return (1, 2, 1)
    if rows:
        return (1, 3, 3)
    return None  # preserve the full configured search if there is no witness


def schedule(p, graph, passes, attempts):
    # Only skip supplementary passes for a path with clearance and arrival reserve.
    if p.increment.limits == (1, 2, 1):
        return None
    return allocation(p, graph, passes, attempts)


class AdaptiveDiscovery(RollingRecovery):
    trajectory_score = staticmethod(arrival_score)
    limits = None
    replacements = ()

    def recovery_policies(self, left, sides):
        # Only displace nominal failures, and keep the original capacity.
        dropped = {f for f, _ in self.replacements}
        yield from (g for _, g in self.replacements)
        yield from (f for f in guarded_recovery(left, sides) if f not in dropped)

    def proposals(self, p):
        super().proposals(p)
        if self.replacements:
            controls = [g.action(p.guidance, p.boundary.env.s) for _, g in self.replacements]
            self.early = tuple(dict.fromkeys([*self.early, *controls]))

    def screen(self, p):
        decision = super().screen(p)
        if decision is not None or p.metrics["full"]:
            return decision
        env = p.boundary.env
        left = min(p.c.depth, env.limit - env.steps)
        if left < 4:
            return None
        # These are the same recovery policies used at the final physical
        # review. The (handle, control) ledger reuses their exact transitions.
        options = list(dict.fromkeys(self.recovery_policies(left, (-1, 1))))
        if left * len(options) > p.remaining_calls(env):
            return None
        before = p.metrics["repair_calls"]
        trials = self.forecast(p, options, "repair_calls")
        section = p.guidance.section(env.s, left)
        extra = []
        if (
            section
            and not any(t.hit and t.gap >= 0.12 and len(t.path) < left for t in trials)
            and p.remaining_calls(env) >= 9 * left
        ):
            # A second bank of turn-and-return profiles is already available
            # to R248 during tracking. Test it here only for unresolved routes.
            extra = self.forecast(p, programs(left, section[3], 0.0), "repair_calls")
            new = sorted(
                (t for t in extra if t.hit),
                key=lambda t: (
                    -arrival_score(
                        len(t.path), t.gap, p.guidance.margin(p.boundary.state(t.handle)), left
                    )
                ),
            )
            rejected = [t.policy for t in trials if not t.hit]
            self.replacements = list(zip(rejected, (t.policy for t in new[:2])))
        rows = [
            [
                i,
                float(t.gap),
                left - len(t.path),
                float(p.guidance.margin(p.boundary.state(t.handle))),
            ]
            for i, t in enumerate(trials + extra)
            if t.hit and not t.failed
        ]
        retained = set(options).difference(f for f, _ in self.replacements)
        retained.update(g for _, g in self.replacements)
        self.limits = resolution(
            [r[1:] for r in rows if (trials + extra)[r[0]].policy in retained]
        )
        p.audit["discovery"] = dict(
            limits=self.limits,
            count=len(trials),
            extra=len(extra),
            replaced=[
                [options.index(f), next(i for i, t in enumerate(extra) if t.policy == g)]
                for f, g in self.replacements
            ],
            hits=rows,
            calls=p.metrics["repair_calls"] - before,
            levels=[],
        )
        return None

    def begin(self):
        super().begin()
        self.grown = 0

    def available_directions(self, planner, exp, directions):
        if self.limits and self.grown >= self.limits[0]:
            return [False] * len(directions)
        return super().available_directions(planner, exp, directions)

    def partition_model(self, p, lower, exp):
        self.admitted = 0
        graph = super().partition_model(p, lower, exp)
        if "discovery" in p.audit:
            if not self.grown:
                p.audit["discovery"]["levels"].append([])
            p.audit["discovery"]["levels"][-1].append(graph.n)
            self.grown += 1
        return graph

    def admit_fine(self, p, active, graph, chain, edges):
        if self.limits and len(chain.layers) > self.limits[1]:
            return {}
        return super().admit_fine(p, active, graph, chain, edges)

    def expand(self, planner, weight, *, fine):
        if not fine and self.limits and self.admitted >= self.limits[2]:
            return False
        return super().expand(planner, weight, fine=fine)

    def admitted_rows(self, planner, graph, edges, point, exp):
        self.admitted += 1
        return super().admitted_rows(planner, graph, edges, point, exp)
