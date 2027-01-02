"""Event-triggered feedback checks and multiscale recovery, with a shared oracle ledger."""

from dataclasses import dataclass, field

from .continuity import Trial
from .planner import Decision
from .route_feedback import Feedback, FeedbackPassage, commit


@dataclass(frozen=True)
class Thresholds:
    gap: float = 0.12
    residual: float = 0.12
    skips: int = 2
    lookahead: int = 2

    def __post_init__(self):
        if not (0 <= self.gap <= 1 and 0 <= self.residual <= 1):
            raise ValueError("expected normalized safety and tracking thresholds")
        if (
            type(self.skips) is not int
            or type(self.lookahead) is not int
            or self.skips < 0
            or self.lookahead < 1
        ):
            raise ValueError("invalid refresh schedule")


@dataclass(frozen=True)
class Curve(Feedback):
    strength: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.strength <= 1:
            raise ValueError("invalid turn strength")

    def action(self, guidance, state, index=0):
        if not 0 <= index < self.remaining:
            raise IndexError("feedback horizon exhausted")
        side = self.side * self.strength if index < self.turning else 0
        return guidance.control(state, self.remaining - index, side)

    def advance(self):
        if self.turning <= 1:
            return super().advance()
        return Curve(self.remaining - 1, self.side, self.turning - 1, self.strength)

    def tolist(self):
        return [*super().tolist(), self.strength]


@dataclass
class Forecast:
    policy: Feedback
    handle: int
    path: list = field(default_factory=list)
    gap: float = 1.0
    hit: bool = False
    failed: bool = False


def basic_policies(guidance, state, left):
    nominal = guidance.horizons(state, left)[0]
    yield Feedback(nominal)
    if left >= 2:
        for side in (-1, 1):
            yield Feedback(left, side, (left + 3) // 4)


def accept(p, decision, event):
    """Commit only the control actually executed. Never promote a prefix to a hit."""
    info = decision.verification
    if "screen" in info:
        data = info["screen"]
        p.feedback = None if event else data["policy"].advance()
        p.suffix = ()
        p.skip_count = data["age"]
        p.last_gap = data["gap"]
    else:
        commit(p, decision, event)
        p.skip_count = 0
        p.last_gap = info["continuation"].get("clearance", 0.0)
    p.expected = None if event else info.get("expected")


class AdaptivePassage(FeedbackPassage):
    initial_policies = staticmethod(basic_policies)

    def __init__(self):
        super().__init__()
        self.repairs = {}
        self.screened = False

    def forecast(self, p, policies, phase, depth=None):
        """Advance by exact (state, control) pairs. Prefixes are reusable in this plan only."""
        sim, stats = p.boundary, p.metrics
        env = sim.env
        trials = [Forecast(f, p.plan_root) for f in dict.fromkeys(policies)]
        live = trials
        i = 0
        while live and (depth is None or i < depth):
            groups = {}
            for trial in live:
                if trial.policy.remaining <= i:
                    continue
                u = trial.policy.action(p.guidance, sim.state(trial.handle), i)
                groups.setdefault((trial.handle, u), []).append(trial)
            missing = [key for key in groups if key not in self.targets]
            if len(missing) > p.remaining_calls(env):
                for t in live:
                    t.failed = True
                break
            if missing:
                states = env.predict_many(
                    [sim.state(h) for h, _ in missing], [a for _, a in missing]
                )
                stats["batch_launches"] += 1
                for name in ("oracle_samples", "batch_queries", phase):
                    stats[name] += len(missing)
                for key, state in zip(missing, states, strict=True):
                    self.targets[key] = sim.register(state)
                    self.rechecked.add(key)
            live = []
            for key, group in groups.items():
                h = self.targets[key]
                if key[0] == p.plan_root:
                    p.root_predictions[key[1]] = h
                x = sim.state(h)
                event = sim.event(h)
                stop = event < 0 or not p.window.contains(env.feat(x))
                gap = p.guidance.clearance(x)
                for t in group:
                    t.handle = h
                    t.gap = min(t.gap, gap)
                    t.failed = stop
                    if not stop:
                        t.path.append(key[1])
                        t.hit = event == 1
                        if not t.hit and i + 1 < t.policy.remaining:
                            live.append(t)
            i += 1
        return trials

    def screen(self, p):
        sim = p.boundary
        env = sim.env
        limit = min(p.c.depth, env.limit - env.steps)
        if limit <= 0 or p.remaining_calls(env) < 3 * limit + 1:
            return None
        self.screened = True
        cfg = p.thresholds
        current = p.feedback
        x = sim.state(p.plan_root)
        if current and current.remaining > limit:
            current = None

        def finish(t, mode, age):
            stats = p.metrics
            stats[mode] += 1
            stats["screen_hits"] += int(t.hit)
            action = t.path[0]
            expected = sim.state(p.root_predictions[action]).copy()
            data = dict(
                policy=t.policy, age=age, gap=t.gap, depth=len(t.path), hit=t.hit, mode=mode
            )
            return Decision(
                p.plan_root, env.steps, action, [], [], [], dict(screen=data, expected=expected)
            )

        prior_hit = False
        if current:
            large = p.expected is None or p.guidance.residual(p.expected, x) > cfg.residual
            p.metrics["large_error"] += int(large)
            short = (
                not large
                and p.last_gap >= cfg.gap
                and p.skip_count < cfg.skips
                and current.remaining > cfg.lookahead + 1
            )
            if short:
                t = self.forecast(p, [current], "screen_calls", cfg.lookahead)[0]
                if (
                    not t.failed
                    and t.gap >= cfg.gap
                    and (t.hit or len(t.path) == cfg.lookahead)
                ):
                    return finish(t, "prefix", p.skip_count + 1)
            t = self.forecast(p, [current], "screen_calls")[0]
            if t.hit and (t.gap >= cfg.gap or len(t.path) == 1):
                return finish(t, "refreshed", 0)
            prior_hit = t.hit
            p.metrics["renewed"] += int(prior_hit)
            p.metrics["prior_lost"] += int(not prior_hit)
        candidates = self.forecast(
            p, self.initial_policies(p.guidance, x, limit), "screen_calls"
        )
        hits = [t for t in candidates if t.hit]
        if hits:
            strong = [t for t in hits if t.gap >= cfg.gap or len(t.path) == 1]
            if strong:
                winner = max(strong, key=lambda t: (-len(t.path), t.gap))
                return finish(winner, "proposed", 0)
        p.metrics["tight" if hits or prior_hit else "no_hit"] += 1
        return None

    def check_prefix(self, p):
        valid = super().check_prefix(p)
        # An unsafe margin must not suppress exploration of alternatives.
        return valid and not self.screened

    def proposals(self, p):
        super().proposals(p)
        if not self.bends:
            return
        x = p.boundary.state(p.plan_root)
        left = min(p.c.depth, p.boundary.env.limit - p.boundary.env.steps)
        extra = [p.guidance.control(x, left, side * 0.5) for side in (-1, 1)]
        old = p.partial_controls
        pool = dict.fromkeys([*self.early, *self.bends.values(), *extra, *old])
        p.partial_controls = tuple(a for a in pool if a not in p.actions)[: len(old)]

    def repair(self, p, rows, safe, trials, left):
        """Full search can vary turn duration and strength on already scored root controls."""
        if (
            left < 5
            or not self.bends
            or any(t.hit and t.clearance >= p.thresholds.gap for t in trials)
        ):
            return []
        ids = {rows[j].action: j for j in safe}
        x = p.boundary.state(p.plan_root)
        bias = sum(self.support.values())
        sides = (-1, 1) if bias < 0 else (1, -1)
        base = (left + 3) // 4
        options = []
        for side in sides:
            for strength in (1.0, 0.5):
                for k in dict.fromkeys((1, max(1, base - 1), base, min(left, base + 1))):
                    if strength == 1 and k == base:
                        continue
                    f = Curve(left, side, k, strength)
                    if f.action(p.guidance, x) in ids:
                        options.append(f)
        p.metrics["repairs"] += len(options)
        extra = []
        for t in self.forecast(p, options, "repair_calls"):
            if not t.hit:
                continue
            trial = Trial(
                ids[t.path[0]],
                left,
                "repair",
                path=t.path,
                state=p.boundary.state(t.handle),
                handle=t.handle,
                hit=True,
                side=t.policy.side,
                clearance=t.gap,
            )
            self.repairs[id(trial)] = t.policy
            extra.append(trial)
        return extra

    def select_hit(self, p, hits, q, report):
        best = super().select_hit(p, hits, q, report)
        if best.source == "repair":
            report["policy"] = self.repairs[id(best)]
            p.metrics["repair_selected"] += 1
        return best
