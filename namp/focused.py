"""Limit physical trials before expansion, then concentrate forward mass."""

from dataclasses import dataclass
from math import log

import numpy as np

from .graph import GOAL, event_of
from .interface import FineGrid, LimitedLayers
from .oracle_reuse import ReusingInterfaces
from .soft_policy import MixedModel
from .witness import measured_returns


@dataclass(frozen=True)
class Focus:
    controls: int = 6
    faces: int = 4
    concentration: float = 0.84
    support_paths: bool = True
    priority_only: bool = True

    def __post_init__(self):
        if type(self.controls) is not int or self.controls < 3:
            raise ValueError("reserve an idle control, a preferred one and an alternative")
        if type(self.faces) is not int or self.faces < 1:
            raise ValueError("at least one initial face required")
        if not 0 <= self.concentration < 1:
            raise ValueError("concentration must be in [0, 1)")


def concentrate(scores, policy, iteration, strength):
    """Epsilon-soft policy on the two strongest measured actions."""
    w = policy.weights(scores, iteration)
    w *= 1 - strength
    w[np.arange(len(scores)), scores.argmax(axis=1)] += strength
    return w


class FocusedFine(FineGrid):
    def policy_weights(self, scores):
        self.ranking = scores
        return concentrate(scores, self.policy, self.iteration, self.focus.concentration)


def desire(exp, preference, axis):
    return 2.0 ** (-min(preference * int(exp[axis]), 1000.0))


class FocusedFaces(LimitedLayers, MixedModel):
    value_only = True
    connectivity_prior = True

    def policy_weights(self, scores):
        FocusedFaces.apply_preferences(self, scores)
        return concentrate(scores, self.policy, self.iteration, self.focus.concentration)

    def apply_preferences(self, scores, start=0):
        # Apply the prior BEFORE restricting support. Neither the measured
        # connectivity nor the individual Q rows are modified.
        temp = self.policy.temperature * self.policy.decay**self.iteration
        for i in range(start, len(self.rows)):
            rows = self.rows[i]
            backward = []
            onward = False
            for j, r in enumerate(rows):
                if r.action[0] == "face":
                    _, axis, _, n, m = r.action
                    pref = desire(self.exp, self.rules.preference, axis)
                    scores[i, j] += temp * (
                        log(pref)
                        + (log(n / m) if getattr(self, "connectivity_prior", True) else 0.0)
                    )
                    # An earlier node normally stops this branch as a repeat.
                    # Retain it if the alternatives are only failed landings.
                    goal = any(event_of(k) == GOAL for k, _ in r.prob)
                    live = next((k for k, _ in r.prob if event_of(k) is None), None)
                    if goal:
                        onward = True
                    elif live is not None:
                        target = self.destination(i, live)
                        if self.point_ix.get(target, self.n) < i:
                            backward.append(j)
                        else:
                            onward = True
            if backward and onward:
                scores[i, backward] = -np.inf


def shortlist(actions, ranked, count, offset):
    """Keep neutral, high-value controls and a rotating omitted control."""
    if len(actions) <= count:
        return actions
    idle = (0.0,) * len(actions[0])
    if idle not in actions:
        return actions
    chosen = {idle}
    for control in ranked:
        if control in actions:
            chosen.add(control)
            if len(chosen) == count - 1:
                break
    rest = [a for a in actions if a not in chosen]
    for k in range(count - len(chosen)):
        chosen.add(rest[(offset + k) % len(rest)])
    return [a for a in actions if a in chosen]


def viable(rows):
    return any(
        prob > 0 and event_of(label) in (None, GOAL)
        for row in rows
        for (label, _), prob in row.prob.items()
    )


class FocusedUpdates(ReusingInterfaces):
    model_type = FocusedFine
    coarse_model_type = FocusedFaces

    def __init__(self):
        super().__init__()
        self.options = {}
        self.drift = None
        self.supported = {}
        self.measured_rows = -1

    def support_root(self, planner, graph, scores):
        if not planner.focus.support_paths:
            return
        if self.measured_rows != len(planner.row_cache):
            sim = planner.boundary
            self.supported = measured_returns(
                planner.plan_root,
                planner.row_cache,
                self.targets,
                sim.event,
                planner.layer_decay,
                min(planner.c.depth, sim.env.limit - sim.env.steps),
            )
            self.measured_rows = len(planner.row_cache)
            planner.metrics["supported_controls"] += len(self.supported)
        for j, row in enumerate(graph.rows[graph.root]):
            if row.action in self.supported and not row.stopped:
                scores[j] = max(scores[j], self.supported[row.action])

    def remaining(self, planner):
        # Reinvest actual savings. Keep the full-block reserve for fallbacks.
        return planner.remaining_calls(planner.boundary.env)

    def model(self, planner, *args, **kwargs):
        graph = super().model(planner, *args, **kwargs)
        graph.focus = planner.focus
        return graph

    def admit_fine(self, planner, active, graph, chain, edges):
        start = len(active)
        added = super().admit_fine(planner, active, graph, chain, edges)
        for handle in active[start:]:
            if handle in self.blocks:
                continue
            # Use only the actual incoming witness, even if several parents
            # land in the same grid cell. Never borrow its next state.
            for i in chain.mass:
                rows = graph.rows[i]
                if not any(handle in w for r in rows for w in r.front.values()):
                    continue
                rank = np.argsort(-graph.ranking[i, : len(rows)], kind="stable")
                ranked = [rows[j].action for j in rank if np.isfinite(graph.ranking[i, j])]
                self.options[handle] = shortlist(
                    planner.actions,
                    ranked,
                    planner.focus.controls,
                    len(chain.layers) + self.iteration + planner.boundary.env.steps,
                )
                break
        return added

    def prepare_block(self, planner, source):
        actions = self.options.get(source, planner.actions)
        if source == planner.plan_root:
            super().prepare_block(planner, source)
            if self.drift is None:
                sim = planner.boundary
                origin = np.asarray(sim.point(source))
                delta = [
                    np.asarray(sim.point(self.targets[source, a])) - origin for a in actions
                ]
                self.drift = np.mean(np.sign(delta), axis=0)
            return
        self.shortlist = True
        try:
            super().prepare_block(planner, source, actions)
            if len(actions) < len(planner.actions) and not viable(self.blocks[source]):
                planner.metrics["control_fallbacks"] += 1
                super().prepare_block(planner, source)
            planner.metrics["controls_omitted"] += len(planner.actions) - len(
                self.blocks[source]
            )
        finally:
            self.shortlist = False

    def sample_faces(self, planner, point, exp, faces):
        # Order the initial batch by desired dimension and observed root motion.
        # Complete every selected m-draw test. Also classify all other faces
        # whose entire source set is covered. Widen if no viable exit is found.
        faces = list(faces)
        if len(faces) <= planner.focus.faces:
            return super().sample_faces(planner, point, exp, faces)

        def priority(face):
            axis, sign = face[:2]
            shift = 0.0 if self.drift is None else sign * self.drift[axis]
            return desire(exp, planner.grid_rules.preference, axis) * (1.0 + 0.9 * shift)

        order = sorted(faces, key=priority, reverse=True)
        prioritize = getattr(self, "prioritize_faces", None)
        if prioritize is not None:
            order = prioritize(planner, point, exp, order)
        sources = {c for *_, draws in order[: planner.focus.faces] for c in draws}
        ready, deferred = [], []
        for face in faces:
            complete = all(c in sources or c in self.probes for c in face[3])
            (ready if complete else deferred).append(face)
        rows = super().sample_faces(planner, point, exp, ready)
        if deferred and not viable(rows):
            planner.metrics["face_fallbacks"] += 1
            rows += super().sample_faces(planner, point, exp, deferred)
            rows.sort(key=lambda r: r.action[1:3])
        else:
            planner.metrics["faces_deferred"] += len(deferred)
        return rows
