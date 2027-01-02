"""Paired segment uncertainty, bounded joint sweeps and incumbent protection."""

from collections import Counter
from time import process_time

from .advance_review import as_program
from .distant_review import Allocation, SpanReview, alert
from .graph import DEAD, FAIL, GOAL, move
from .horizon import HorizonReview, pressure
from .interface import action_row


class RollingBudget(Allocation):
    @staticmethod
    def keep_gap(section, prior, left):
        # A new obstacle can make the existing control fragile even with time in reserve.
        return 0.33 if section else 0.18

    def probe(self, paths, evaluate, info, left, side):
        reason = alert(max(paths, key=lambda x: x.score), left)
        can_gain_time = reason == "deadline" and all(
            r.event != 1 or r.steps >= left for r in paths
        )
        self.advance = can_gain_time
        return super().probe(paths, evaluate, info, left, side)


class GuardedBudget(RollingBudget):
    """Compare the same two policies under the same signed forecast."""

    def compare(self, env, g, paths, current, hits, left, info, **kwargs):
        best = hits[0]
        if info["keep"] or left < 3 or best.steps <= 1:
            return best
        late = best.steps == left
        needs_test = best.gap < 0.22 or late
        incumbent = paths[0] if current is not None and paths[0].event == 1 else None
        dispute = (
            incumbent is not None
            and best.first != incumbent.first
            and incumbent.steps > 1
            and best.score - incumbent.score <= 0.08
            and incumbent.gap >= 0.12
        )
        if not (needs_test or dispute):
            return best
        if not needs_test and (
            self.room < 50 * left
            or (self.deadline is not None and self.deadline - process_time() < 0.045)
        ):
            return best
        rival = (
            incumbent
            if dispute
            else next((r for r in hits if r.first != best.first and r.steps > 1), None)
        )
        candidates = [best, rival] if rival else [best]
        j, record = pressure(env, g, candidates, late and best.gap >= 0.22, left, **kwargs)
        info["pressure"] = record
        info["calls"] += record["calls"]
        if dispute:
            raw = record["scores"][0] - record["scores"][1]
            # Do not keep a slower incumbent when a complete step can be gained
            # without giving up route support or clearance.
            protect = not (best.steps < incumbent.steps and best.gap >= incumbent.gap)
            previous = j
            if protect and 0 <= raw < 0.035:
                j = 1
            info["dispute"] = dict(
                margin=float(raw),
                veto=j != previous,
                kept=bool(j),
                best=best.steps,
                prior=incumbent.steps,
            )
        return candidates[j]


class PaceReview(SpanReview):
    allocation_type = RollingBudget

    def after_observation(self, p):
        env = p.boundary.env
        self.allocation = self.allocation_type(
            True, p.remaining_calls(env), self.stop if self.tight_cpu else None
        )
        return HorizonReview.after_observation(self, p)

    def screen(self, p):
        d = super().screen(p)
        if d is not None:
            return d
        if self.tight_cpu:
            if self.narrow:
                self.extend_bank = self.stop - process_time() > 0.090
                p.audit["corridor"]["enabled"] = self.extend_bank
            else:
                # The adaptive controller still backs up three complete joint graphs.
                self.limits = self.original = self.final = (1, 1, 2)
                self.last_pass = p.c.value_iterations
                p.audit["short"] = True
        return None

    def begin(self):
        super().begin()
        if self.narrow:
            # Fine root quadrature and the verified control bank remain active.
            # Allocate the freed nonroot work to the first coarse comparison.
            count = 8 if self.extend_bank else 2
            if self.tight_cpu:
                count = 4 if self.extend_bank else 1
            self.limits = (1, 0, count if self.pending else int(not self.tight_cpu))

    def expand(self, p, weight, *, fine):
        if self.tight_cpu and self.narrow and self.stop - process_time() < 0.078:
            return False
        return super().expand(p, weight, fine=fine)

    def propose_after_backup(self, p):
        if self.pending and self.tight_cpu and self.stop - process_time() < 0.085:
            self.pending = False
            self.log["mode"] = "cpu"
            return
        return super().propose_after_backup(p)


def branch_law(nominal, outcomes):
    """Keep the original duration and each observed stopping time."""
    law = Counter({nominal: 0.5})
    if len(outcomes) != 2:
        raise ValueError("two signed outcomes required")
    for out in outcomes:
        law[out] += 0.25
    return dict(law)


def segment(env, g, policy, source, start, end, inside, charge):
    # The source already carries the velocity at the prefix endpoint.
    # Integrate the common first action once, then split at the innovation.
    winds = g.paired_wind(source, end - start, False)
    active = [0, 1]
    result = [None, None]
    states = [source, source]
    for t in range(start, end):
        ids = {}
        order = []
        for j in active:
            x = states[j]
            u = policy.action(g, x, t)
            key = (x.tobytes(), u)
            if key not in ids:
                ids[key] = (len(ids), x, u)
            order.append(ids[key][0])
        batch = list(ids.values())
        charge(len(batch))
        ys = env.predict_many([r[1] for r in batch], [r[2] for r in batch])
        keep = []
        for j, src in zip(active, order, strict=True):
            y = ys[src].copy()
            g.kick(y[None], winds[j, t - start])
            event = int(env.event(y))
            boundary = not inside(env.feat(y))
            states[j] = y
            if boundary or event or t + 1 == end:
                result[j] = (y, 2 if boundary else event, t + 1 - start)
            else:
                keep.append(j)
        active = keep
        if not active:
            break
    return result


class TrustReview(PaceReview):
    def root_rows(self, p, point, exp):
        rows = super().root_rows(p, point, exp)
        if self.pending and self.extend_bank:
            self.probed = set()
            p.audit["corridor"]["checks"] = []
        return rows

    def admission_order(self, p, graph, masses):
        ranked = super().admission_order(p, graph, masses)
        if self.pending and self.extend_bank and graph.n == 1:
            lat = [
                as_program(self.samples_bank[self.corridor_paths[k][0]].policy).lateral[0]
                for k, w in ranked
                if w > 0 and k in self.corridor_paths
            ]
            self.competing = len(lat) == 2 and max(lat) - min(lat) >= 0.15
        return ranked

    def continuation(self, p, point, exp):
        row = super().continuation(p, point, exp)
        if row is None or not self.competing:
            return row
        k, a, _ = self.corridor_paths[point]
        n = row.action[2]
        trial = self.samples_bank[k]
        env = p.boundary.env
        if (
            k in self.probed
            or trial.gap > 0.35
            or self.allowance(p) < 2 * n + 4
            or (self.tight_cpu and self.stop - process_time() < 0.090)
        ):
            return row
        self.probed.add(k)
        sim = p.boundary
        h = p.plan_root
        for u in trial.path[:a]:
            h = self.targets[h, u]
        before = env.calls

        def charge(m):
            p.metrics["batch_launches"] += 1
            for key in ("oracle_samples", "batch_queries", "repair_calls"):
                p.metrics[key] += m

        out = segment(
            env, p.guidance, trial.policy, sim.state(h), a, a + n, p.window.contains, charge
        )
        nominal = next(iter(row.prob))
        answers = []
        checks = []
        for y, event, duration in out:
            if event:
                label = {1: GOAL, -1: FAIL, 2: DEAD}[event]
            else:
                dest = p.window.project(sim.point(sim.register(y)), exp)
                label = move(point, dest) if dest != point else DEAD
            answers.append((label, duration))
            checks.append(
                [
                    event,
                    duration,
                    int(label == nominal[0]),
                    [round(float(z), 9) for z in env.feat(y)],
                ]
            )
        used = env.calls - before
        assert used <= 2 * n - 1
        p.audit["corridor"]["checks"].append([k, a, a + n, used, checks])
        return action_row(row.action, branch_law(nominal, answers), p.layer_decay, samples=3)


class GuardedReview(TrustReview):
    allocation_type = GuardedBudget
