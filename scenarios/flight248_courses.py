"""Held-out obstacle layouts. No controller reads the layout IDs."""

from .flight_courses import CourseMixin


class OffsetGates(CourseMixin):
    # Two narrow apertures at different offsets, followed by open space.
    post_radius = 0.44
    layout = ((1.56, -0.22), (1.56, 1.06), (2.58, -0.59), (2.58, 0.67))


class Weave(CourseMixin):
    post_radius = 0.41
    layout = ((1.32, -0.24), (2.28, 0.32), (2.93, -0.62))
