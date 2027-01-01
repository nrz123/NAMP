"""Out-of-sample test. A vertical exclusion cylinder halfway to the goal."""

from math import hypot

import numpy as np


class PostMixin:
    post_radius = 0.40

    def initial(self, rng):
        x = super().initial(rng)
        self.post = self.goal[:2] * 0.5
        return x

    def clearance(self, s):
        return hypot(s[0] - self.post[0], s[1] - self.post[1]) - self.post_radius

    def event(self, s):
        return -1 if self.clearance(s) <= 0 else super().event(s)

    def anchor_distances(self, feature):
        x, y, z, r, p, w = feature[:6]
        near = min(
            self.clearance(feature),
            self.boundary_radius - hypot(x, y),
            1 - abs(z),
            0.75 - hypot(r, p),
            1 - abs(w),
        )
        goal = hypot(x - self.goal[0], y - self.goal[1], z) - self.radius
        return ((max(0.0, goal), 1.0), (max(0.0, near), -1.0))

    def region_anchor_box(self, lower, upper):
        if self._intersects_failure(lower, upper, self.boundary_radius):
            return -1.0
        far = [max(abs(lower[i] - c), abs(upper[i] - c)) for i, c in enumerate(self.post)]
        if hypot(*far) <= self.post_radius:
            return -1.0
        return self.region_goal_box(lower, upper)

    def _blocked(self, paths):
        return ((paths[..., :2] - self.post) ** 2).sum(axis=-1) <= self.post_radius**2

    def path_events(self, paths):
        return np.where(self._blocked(paths), -1, super().path_events(paths))

    def predict(self, state, action):
        return self.predict_many([state], [action])[0]

    def predict_many(self, states, actions, *, state_path=None, **kw):
        # Translation reuse must cache the free motion, never its collision
        # label. PathCache recomputes path_events after each spatial shift.
        if state_path is not None:
            return super().predict_many(states, actions, state_path=state_path, **kw)
        path = np.empty((len(states), self.substeps, 12))
        end = super().predict_many(states, actions, state_path=path, **kw)
        hit = self._blocked(path)
        rows = np.flatnonzero(hit.any(axis=1))
        if len(rows):
            end[rows] = path[rows, hit[rows].argmax(axis=1)]
        return end

    def training_identity(self):
        return dict(super().training_identity(), exclusion_radius=self.post_radius)


class OffsetMixin(PostMixin):
    """The exclusion cylinder alternates sides without changing the starts or wind."""

    post_radius = 0.65

    def initial(self, rng):
        x = super().initial(rng)
        dx, dy = self.goal[:2]
        self.post += (-1) ** self.seed * 0.35 * np.array([-dy, dx]) / hypot(dx, dy)
        return x
