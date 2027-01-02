"""Directed sampling with a positive witness pass and exhaustive recovery."""

from math import sqrt

import numpy as np

from .focused import desire, viable
from .graph import FAIL, GOAL
from .interface import LIVE, face_row
from .passage import PassageUpdates
from .recovery_review import RecoveryReview
from .rolling_faces import Evidence, ReuseBallots


class Block(ReuseBallots, PassageUpdates):
    """Reuse a sample only with exactly the same ordered set of controls."""

    def __init__(self, p, actions):
        super().__init__()
        self.actions = actions
        self.store = p.sample_banks.setdefault(actions, Evidence())

    def face_controls(self, planner):
        return self.actions


def combine_vote(a, b):
    for value in (GOAL, LIVE, FAIL):
        if value == a or value == b:
            return value
    return None


def witnessed(labels):
    return bool(labels) and all(v in (LIVE, GOAL) for v in labels)


class DemandReview(RecoveryReview):
    block_type = Block

    def __init__(self):
        super().__init__()
        self.prefix = None
        self.short_edges = set()
        self.conditioned = {}

    def screen(self, p):
        # PairedFace draws and refinement are tied to the episode, not its clock.
        p.window.seed = (*p.window.seed[:2], 0)
        p.window.draw_pairs = p.fixed_draws
        return super().screen(p)

    def prepare_order(self, p):
        sim = p.boundary
        controls = p.probe_actions
        fine = p.regions.view(p.fine_exp)
        root = np.asarray(sim.state(p.plan_root))
        end = []
        values = []
        for a in controls:
            h = p.root_predictions[a]
            end.append(sim.state(h))
            event = sim.event(h)
            if event:
                values.append(float(event))
            else:
                item = fine.vector(sim.point(h))
                values.append(item.value - p.c.risk_weight * sqrt(item.variance))
        displacement = (np.array(end) - root) / p.h
        value = np.asarray(values)
        advantage = np.tanh((value - np.median(value)) / max(0.03, float(value.std())))
        # Take neutral plus the most promising measured control, not a new root trial.
        idle = next(a for a in controls if not any(a))
        j = max((i for i, a in enumerate(controls) if a != idle), key=values.__getitem__)
        first = (idle, controls[j])
        self.prefix = self.block_type(p, first)
        self.suffix_block = self.block_type(p, tuple(a for a in controls if a not in first))
        self.motion_prior = {}
        for sign in (-1, 1):
            motion = np.clip(sign * displacement, 0, 1)
            self.motion_prior[sign] = (motion * (1 + 0.25 * advantage[:, None])).max(axis=0)

    def order_faces(self, p, point, exp, faces):
        view = p.regions.view(exp)
        revision = view.field.revision
        # Multiple uncoarsened directions share the same two fine sources.
        # Probe that pair once. The normal bound ranks faces, never certifies a hit.
        shared = next((f[3] for f in faces if not exp[f[0]]), ())
        if shared:
            self.prefix.prepare_paths(p, shared)
        graph = self.graphs.get(tuple(exp))
        known_points = graph.point_ix if graph is not None else {}
        scores = {}
        for i, sign, dest, draws in faces:
            item = view.cache.get(dest)
            known = item is not None and item[0] == revision
            estimate = view.vector(dest) if known else None
            value = estimate.value if known else 0.0
            uncertainty = sqrt(estimate.variance) if known else p.c.unknown_std
            prior = self.motion_prior[sign][i]
            shift = 0 if self.drift is None else sign * self.drift[i]
            if draws == shared:
                low, high, _ = p.window._bounds(i, dest[i], view.width[i])
                reaches = 0
                for c in draws:
                    bounds = self.prefix.extrema.get(c)
                    if bounds is not None:
                        reaches += int(bounds[1][i] >= low if sign > 0 else bounds[0][i] < high)
                prior += 2.5 * reaches / len(draws)
            if dest in known_points:
                prior -= 2.0
            scores[dest] = desire(exp, p.grid_rules.preference, i) * (
                1.0 + 0.65 * shift + prior + 0.35 * value + 0.1 * uncertainty
            )
        order = sorted(faces, key=lambda x: -scores[x[2]])
        n = min(len(order), p.focus.faces)
        if n and n < len(order) and scores[order[n][2]] >= 0.99 * scores[order[n - 1][2]]:
            n += 2
        return self.prioritize_faces(p, point, exp, order), n

    def entry_paths(self, key, cell):
        # Adding a new control elsewhere must not rewrite earlier entry evidence.
        return (self.prefix.probes if key in self.short_edges else self.probes)[cell]

    def complete(self, p, exp, faces, prefix):
        tail = self.suffix_block
        second = tail.edge_votes(p, exp, faces)
        for (_, _, dest, draws), (_, _, _, a), (_, _, _, b) in zip(
            faces, prefix, second, strict=True
        ):
            for c in draws:
                if c not in self.probes:
                    left, right = self.prefix.probes[c], tail.probes[c]
                    self.probes[c] = (
                        None
                        if left is None
                        else tuple(
                            np.concatenate((x, y)) for x, y in zip(left, right, strict=True)
                        )
                    )
            yield [combine_vote(x, y) for x, y in zip(a, b, strict=True)]

    def edge_votes(self, p, exp, faces):
        # AdaptivePassage requests extra cells only for a split vote. Always
        # complete all original controls for these extra samples as well.
        first = list(self.prefix.edge_votes(p, exp, faces))
        for (i, sign, dest, _), v in zip(
            faces, self.complete(p, exp, faces, first), strict=True
        ):
            yield i, sign, dest, v

    def initial_faces(self, p, point, exp, faces):
        faces = list(faces)
        stats = p.metrics
        stats["face_batches"] += 1
        if not faces:
            return []
        if self.prefix is None:
            self.prepare_order(p)
        order, n = self.order_faces(p, point, exp, faces)
        batch, rest = order[:n], order[n:]
        rows = []

        def accept(face, labels):
            i, sign, dest, draws = face
            self.checked.append((*face, labels))
            stats["interfaces"] += 1
            stats["interface_draws"] += len(draws)
            row = face_row(point, dest, i, sign, labels, p.layer_decay)
            if row is not None:
                rows.append(row)
                stats["interface_hits"] += row.action[3]
                stats["connected_faces"] += 1

        # A miss in the prefix is unknown. A complete positive row is already
        # an existence witness for every source. Never turn partial hits into
        # n/m by marking the other draws DEAD.
        first = list(self.prefix.edge_votes(p, exp, batch))
        stats["examined_faces"] += len(batch)
        found = [witnessed(f[-1]) for f in first]
        graph = self.graphs.get(tuple(exp))
        novel = any(
            ok and (graph is None or f[2] not in graph.point_ix)
            for ok, f in zip(found, batch, strict=True)
        )
        # Do not defer a goal actually seen on just one member of a pair.
        partial_goal = any(
            not ok and GOAL in row[-1] for ok, row in zip(found, first, strict=True)
        )
        if novel and not partial_goal and not self.exploring(p, point, exp):
            stats["short_batches"] += 1
            for face, entry, ok in zip(batch, first, found, strict=True):
                if ok:
                    self.short_edges.add((point, face[2], exp))
                    accept(face, entry[-1])
            stats["unresolved_faces"] += len(batch) - sum(found)
        else:
            for face, labels in zip(batch, self.complete(p, exp, batch, first), strict=True):
                accept(face, labels)
        if rest and not viable(rows):
            stats["face_fallbacks"] += 1
            stats["examined_faces"] += len(rest)
            for face, entry in zip(rest, self.edge_votes(p, exp, rest), strict=True):
                accept(face, entry[-1])
        else:
            stats["faces_deferred"] += len(rest)
        rows.sort(key=lambda r: r.action[1:3])
        return rows

    def rows_at(self, p, point, exp):
        if (point, exp) in self.rows_cache:
            p.metrics["row_hits"] += 1
        return super().rows_at(p, point, exp)

    def condition(self, p, rows, evidence):
        if not evidence:
            return rows
        # Base rows live in rows_cache until this decision ends. Incoming mass
        # can change after value backup even if the same point was admitted.
        key = id(rows), tuple(evidence)
        if key not in self.conditioned:
            self.conditioned[key] = super().condition(p, rows, evidence)
        else:
            p.metrics["condition_hits"] += 1
        return self.conditioned[key]
