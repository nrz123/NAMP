"""Mirrored walls on Flight203. A pair changes only which side is open."""

from .flight_courses import CourseMixin

# Distance along the goal axis, near and far edges of the opening at that plane.
OPENINGS = {"bank": (2.1, 0.55, None), "window": (2.4, 0.48, 1.28), "slot": (2.4, 0.32, 0.76)}


def wall(course, sign, *, opening=None):
    if sign not in (-1, 1):
        raise ValueError("the side must be -1 or +1")
    d, near, far = OPENINGS[course] if opening is None else opening
    r = 0.46
    # Overlapping columns extend past the 5 m flight domain.
    offsets = [near - r - i * 0.65 for i in range(10)]
    if far is not None:
        offsets.extend(far + r + i * 0.65 for i in range(8))

    class Wall(CourseMixin):
        post_radius = r

        def initial(self, rng):
            # Cancel CourseMixin's odd-seed mirroring. The sign is in the
            # same goal-aligned frame for every seed, independent of stream.
            self.layout = tuple((d, (-1) ** self.seed * sign * b) for b in offsets)
            return super().initial(rng)

    return Wall
