"""Optional multi-action propagation for the regional direct engine.

Keep the Q operator, physical controls and safety tests separate from the
policy-weighted transition law exported to each successive scale.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .graph import Row, discounted_coefficients
from .mapped import MappedModel
from .replay import ReusingModel, ReusingUpdates


@dataclass(frozen=True)
class SoftPolicy:
    temperature: float = 0.06
    decay: float = 1.0
    top_k: int | None = None

    def __post_init__(self):
        if not (np.isfinite(self.temperature) and self.temperature > 0 and 0 < self.decay <= 1):
            raise ValueError("invalid soft policy")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError("invalid top_k")

    def weights(self, scores, iteration):
        # Scores have the same -inf mask and stable tie order as greedy diffusion.
        z = np.asarray(scores, dtype=float)
        if self.top_k is not None and z.shape[1] > self.top_k:
            keep = np.argsort(-z, axis=1, kind="stable")[:, : self.top_k]
            masked = np.full_like(z, -np.inf)
            np.put_along_axis(masked, keep, np.take_along_axis(z, keep, axis=1), axis=1)
            z = masked
        w = np.exp(
            (z - np.max(z, axis=1, keepdims=True)) / (self.temperature * self.decay**iteration)
        )
        return w / w.sum(axis=1, keepdims=True)


def combine(rows, weights, decay):
    """Combine equal destinations, retaining each continuous witness's share."""
    indices = np.flatnonzero(weights)
    if len(indices) == 1:
        return rows[indices[0]]
    law, raw, rewards = Counter(), Counter(), Counter()
    front = defaultdict(Counter)
    anchors = set()
    inferred = False
    for j in indices:
        r, w = rows[j], float(weights[j])
        for edge, p in r.prob.items():
            law[edge] += w * p
            for key, share in r.front.get(edge, {}).items():
                front[edge][key] += w * share
        for edge, p in r.law.items():
            raw[edge] += w * p
        for edge, rwd in r.rewards.items():
            rewards[edge] += w * rwd
        anchors.update(r.anchors)
        inferred |= r.inferred
    # In the direct engine validation is the same physical law.
    return Row(
        action=("policy",),
        prob=dict(law),
        coefficient=discounted_coefficients(law, decay),
        cost=0.0,
        front=dict(front),
        anchors=anchors,
        validation=dict(law),
        raw=dict(raw),
        raw_validation=dict(raw),
        rewards=dict(rewards),
        inferred=inferred,
    )


class MixedModel(MappedModel):
    """The modal index identifies the row for bookkeeping, never the only successor."""

    # Historical forward policies include the exploration bonus. A geometric
    # child has no search visits of its own, so its law can use Q alone.
    value_only = False

    def policy_weights(self, scores):
        return self.policy.weights(scores, self.iteration)

    def plan_select(self):
        stamp = self.regions.field.revision, self.root_choice
        if self._selection is None or self._selection[0] != stamp:
            values = self.values()
            for i, v in self.hints.items():
                values[i] = v
            scores = self.scores(values=values)
            if not self.value_only:
                scores = scores + self.bonus
            for i in range(self.n):
                self.mask_stopped(i, scores[i])
            self.weights = self.policy_weights(scores)
            for i in np.flatnonzero(self._dead):
                # No action is selectable. The placeholder sends all mass to DEAD.
                self.weights[i] = 0
                self.weights[i, 0] = 1
            if self.root_choice is not None:
                self.weights[self.root] = 0
                self.weights[self.root, self.root_choice] = 1
            self._selection = stamp, self.weights.argmax(axis=1)
            self.mixed = {}
            self._transitions.clear()
            # Admitting points can change scores even with an unchanged modal action.
            self.snapshots.clear()
        return self._selection[1]

    def forward_row(self, i, j):
        if i not in self.mixed:
            self.mixed[i] = combine(self.rows[i], self.weights[i], self.decay)
        return self.mixed[i]


class FineMixed(MixedModel):
    deterministic = True  # Each individual physical control has a single successor.
    single_variance = ReusingModel.single_variance


class SoftUpdates(ReusingUpdates):
    model_type = FineMixed
    coarse_model_type = MixedModel
    iteration = -1

    def begin(self):
        super().begin()
        self.iteration += 1

    def model(self, planner, *args, **kwargs):
        g = super().model(planner, *args, **kwargs)
        g.policy = planner.soft_policy
        g.iteration = self.iteration
        g.decay = planner.layer_decay
        return g

    def bucket(self, planner, projection, children, build):
        # The deterministic one-edge projection shortcut does not apply.
        return build(planner, projection, children)
