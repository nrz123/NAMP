"""Duration-aware root options built from the current planning ledger."""

import numpy as np

from .adaptive_discovery import arrival_score
from .graph import move
from .horizon import HorizonReview
from .interface import action_row
from .planner import Decision
from .rolling_faces import GrowingFaces


class PrefixGraph(GrowingFaces):
    def policy_weights(self, scores):
        # Prior for diffusion only. Leave the transition and Bellman reward intact.
        scores = scores.copy()
        for j, r in enumerate(self.rows[self.root]):
            if r.action[0] == "prefix":
                scores[self.root, j] += 0.22 * min(1.0, r.action[2] / 0.45)
        return super().policy_weights(scores)


def edge(src, dst, k, progress, steps, decay):
    if dst == src or steps < 2:
        raise ValueError("invalid prefix")
    return action_row(("prefix", k, progress), {(move(src, dst), steps): 1.0}, decay)


def rank(rows):
    # A backed value is evidence only for the path that generated the endpoint.
    plain = [x[1] + 0.035 * x[2] for x in rows]
    aided = [s + 0.07 * x[3] for s, x in zip(plain, rows, strict=True)]
    return int(np.argmax(plain)), int(np.argmax(aided)), aided


class PrefixReview(HorizonReview):
    coarse_model_type = PrefixGraph
    collecting = False

    def forecast(self, p, policies, phase, depth=None):
        batch = super().forecast(p, policies, phase, depth)
        if self.collecting and phase == "repair_calls" and depth is None:
            self.samples_bank.extend(batch)
        return batch

    def screen(self, p):
        self.samples_bank = []
        self.prefixes = []
        self.prefix_rows = {}
        self.last = None
        self.collecting = not p.metrics["full"]
        d = super().screen(p)
        self.collecting = False
        if d is None and "discovery" in p.audit:
            self.build_bank(p)
        return d

    def build_bank(self, p):
        sim = p.boundary
        x = sim.state(p.plan_root)
        dx, dy, _ = p.guidance.bearing(x)
        items = []
        for i, t in enumerate(self.samples_bank):
            h = p.plan_root
            gap = 1.0
            best = None
            for n, u in enumerate(t.path[:6], 1):
                h = self.targets[h, u]
                if sim.event(h):
                    break
                y = sim.state(h)
                gap = min(gap, p.guidance.clearance(y))
                advance = float(dx * (y[0] - x[0]) + dy * (y[1] - x[1]))
                if n >= 2 and advance >= 0.15 and gap > 0:
                    best = (advance + 0.18 * gap, i, n, advance, h)
            if best:
                items.append(best)
        # Spend the scarce admission slots on witnessed routes first, without
        # ever assigning a terminal label or reward to their prefixes.
        seen = set()
        for _, i, n, advance, h in sorted(
            items, key=lambda r: (not self.samples_bank[r[1]].hit, -r[0])
        ):
            head = self.samples_bank[i].path[0]
            if head not in seen:
                self.prefixes.append((i, n, advance, sim.point(h)))
                seen.add(head)
                if len(seen) == 3:
                    break
        p.audit["options"] = [[i, n, round(a, 8)] for i, n, a, _ in self.prefixes]
        p.audit["access"] = []

    def proposals(self, p):
        super().proposals(p)
        controls = [t.path[0] for t in self.samples_bank if t.hit and not t.failed]
        self.early = tuple(dict.fromkeys([*self.early, *controls]))

    def root_rows(self, p, point, exp):
        original = super().root_rows(p, point, exp)
        if not self.prefixes:
            return original
        if exp not in self.prefix_rows:
            view = p.regions.view(exp)
            extra = []
            seen = {point}
            for i, n, progress, cell in self.prefixes:
                dst = p.window.project(cell, exp)
                if dst in seen or view.anchor(dst) is not None:
                    continue
                extra.append(edge(point, dst, i, progress, n, p.layer_decay))
                seen.add(dst)
            self.prefix_rows[exp] = (
                [r for r in original if not r.stopped] + extra if extra else original
            )
        return self.prefix_rows[exp]

    def partition_model(self, p, lower, exp):
        graph = super().partition_model(p, lower, exp)
        self.last = graph
        if "access" in p.audit:
            admitted = []
            for r in graph.rows[graph.root]:
                if (
                    r.action[0] == "prefix"
                    and graph.destination(graph.root, next(iter(r.prob))[0]) in graph.point_ix
                ):
                    admitted.append(r.action[1])
            p.audit["access"].append(admitted)
        return graph

    def admit_fine(self, p, active, graph, chain, edges):
        # Concentrate on one new physical state per layer only after a fully
        # verified arrival with clearance and time or terminal margin.
        self.fine_quota = 1 if self.original == (1, 2, 1) else None
        return super().admit_fine(p, active, graph, chain, edges)

    def expand(self, planner, weight, *, fine):
        if fine and getattr(self, "fine_quota", None) is not None:
            if not self.fine_quota:
                planner.metrics["fine_build_budget_omitted_mass"] += weight
                return False
            if super().expand(planner, weight, fine=True):
                self.fine_quota -= 1
                return True
            return False
        return super().expand(planner, weight, fine=fine)

    def choose_ready(self, p, graph, step, passes, credits):
        z = p.audit.get("discovery")
        if not z or not z["hits"] or self.last is None:
            return None
        env = p.boundary.env
        tight = env.cpu_budget <= 0.25 or env.call_budget <= 512
        if self.original != (1, 2, 1) and not tight:
            return None
        q, _ = p._root_scores(graph, passes[-1].get("missing"))
        fine = {
            r.action: float(np.clip(v, -1, 1))
            for r, v in zip(graph.rows[graph.root], q)
            if np.isfinite(v)
        }
        g = self.last
        coarse = {}
        for i, n, _, pt in self.prefixes:
            dst = p.window.project(pt, tuple(g.exp))
            j = g.point_ix.get(dst)
            if j is not None and i in p.audit["access"][-1] and g.assigned(j):
                coarse[i] = float(np.clip(g.read(j) * p.layer_decay**n - g.read(g.root), -1, 1))
        left = env.limit - step
        rows = []
        for i, gap, slack, m in z["hits"]:
            t = self.samples_bank[i]
            if t.path[0] not in fine:
                continue
            if not tight and (gap < 0.12 or (slack < 1 and m < 0.35)):
                continue
            rows.append(
                [
                    i,
                    float(arrival_score(len(t.path), gap, m, left)),
                    fine.get(t.path[0], 0.0),
                    coarse.get(i, 0.0),
                ]
            )
        if not rows:
            return None
        base, k, scores = rank(rows)
        if hasattr(self, "route_scores"):
            scores = self.route_scores(p, rows, scores)
            k = int(np.argmax(scores))
        best = self.samples_bank[rows[k][0]]
        u = best.path[0]
        p.audit["ready"] = dict(
            rows=rows,
            base=base,
            choice=k,
            changed=self.samples_bank[rows[base][0]].path[0] != u,
            tight=tight,
        )
        info = dict(
            policy=best.policy,
            age=0,
            gap=best.gap,
            depth=len(best.path),
            hit=True,
            mode="proposed",
        )
        p.metrics["witness_decisions"] += 1
        p.metrics["measured_goal"] += 1
        p.metrics["chosen_measured_goal"] += 1
        return Decision(
            p.plan_root,
            step,
            u,
            passes,
            credits,
            [(self.samples_bank[r[0]].path[0], v) for r, v in zip(rows, scores, strict=True)],
            dict(screen=info),
        )
