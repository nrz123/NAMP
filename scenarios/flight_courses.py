"""Two exclusion courses for the existing Flight203 rigid body."""

from math import hypot

import numpy as np

from .flight_post import PostMixin


class CourseMixin(PostMixin):
    # (distance along the goal axis, lateral distance). Mirror the course
    # across the goal axis without changing the starts or the wind stream.
    layout = ()

    def initial(self, rng):
        x = super().initial(rng)
        axis = self.goal[:2] / np.linalg.norm(self.goal[:2])
        normal = (-1) ** self.seed * np.array([-axis[1], axis[0]])
        self.posts = tuple(tuple(d * axis + b * normal) for d, b in self.layout)
        self.post = np.array(self.posts[0])
        self.centers = np.asarray(self.posts)
        return x

    def clearance(self, s):
        return min(hypot(s[0] - x, s[1] - y) for x, y in self.posts) - self.post_radius

    def _blocked(self, paths):
        delta = paths[..., None, :2] - self.centers
        return ((delta**2).sum(axis=-1) <= self.post_radius**2).any(axis=-1)

    def region_anchor_box(self, lower, upper):
        if self._intersects_failure(lower, upper, self.boundary_radius):
            return -1.0
        for center in self.posts:
            far = [max(abs(lower[i] - c), abs(upper[i] - c)) for i, c in enumerate(center)]
            if hypot(*far) <= self.post_radius:
                return -1.0
        return self.region_goal_box(lower, upper)

    def training_identity(self):
        return dict(super().training_identity(), course=[list(v) for v in self.layout])


class GatesMixin(CourseMixin):
    post_radius = 0.41
    layout = ((1.38, -0.25), (1.38, 0.93), (2.48, -0.10), (2.48, 1.08))


class SlalomMixin(CourseMixin):
    post_radius = 0.45
    layout = ((1.38, -0.26), (2.52, 0.26))
