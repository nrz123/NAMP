"""Optional lossless disjoint geometry for inspecting cuts, never part of a planning graph.

All bounds use half a finest cell as one integer unit. Fixed anchors stay an
independent absorbing layer; only ordinary estimates are materialized here.
"""

from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Tile:
    lo: tuple
    hi: tuple
    value: float
    variance: float

    def subtract(self, lo, hi):
        """Remove a known nonempty intersection in at most 2d disjoint slabs."""
        left, right = list(self.lo), list(self.hi)
        for i in range(len(left)):
            if left[i] < lo[i]:
                end = right.copy()
                end[i] = lo[i]
                yield Tile(tuple(left), tuple(end), self.value, self.variance)
                left[i] = lo[i]
            if right[i] > hi[i]:
                start = left.copy()
                start[i] = hi[i]
                yield Tile(tuple(start), tuple(right), self.value, self.variance)
                right[i] = hi[i]


def coalesce(tiles):
    """Repeat exact face joins until no more rectangular unions exist."""
    blocks = list(tiles)
    if len(blocks) < 2:
        return blocks
    while True:
        n = len(blocks)
        for i in range(len(blocks[0].lo)):
            groups = defaultdict(list)
            for box in blocks:
                key = (
                    box.value,
                    box.variance,
                    box.lo[:i] + box.lo[i + 1 :],
                    box.hi[:i] + box.hi[i + 1 :],
                )
                groups[key].append(box)
            blocks = []
            for row in groups.values():
                row.sort(key=lambda t: t.lo[i])
                last = row[0]
                for box in row[1:]:
                    if last.hi[i] == box.lo[i]:
                        last = Tile(last.lo, box.hi, last.value, last.variance)
                    else:
                        blocks.append(last)
                        last = box
                blocks.append(last)
        if len(blocks) == n:
            return blocks


class Partition:
    """Compare explicit cutting with overlays on small-width lattices.

    Bit masks index covered half-cell intervals, including fragments without
    any lattice center. Free slots are reused. Overwriting an estimate always
    subtracts the entire intersecting part before adding the new rectangle.
    """

    def __init__(self, dimension, *, merge=True):
        if type(dimension) is not int or dimension < 1:
            raise ValueError("expected a positive dimension")
        self.axes = [{} for _ in range(dimension)]
        self.boxes = {}
        self.free = []
        self.merge = merge
        self.merged = 0
        self.peak = 0

    def _add(self, box):
        slot = self.free.pop() if self.free else len(self.boxes)
        self.boxes[slot] = box
        bit = 1 << slot
        for axis, a, b in zip(self.axes, box.lo, box.hi, strict=True):
            for x in range(a, b):
                axis[x] = axis.get(x, 0) | bit

    def _remove(self, slot):
        block = self.boxes.pop(slot)
        mask = ~(1 << slot)
        for axis, a, b in zip(self.axes, block.lo, block.hi, strict=True):
            for x in range(a, b):
                axis[x] &= mask
                if not axis[x]:
                    del axis[x]
        self.free.append(slot)
        return block

    def lookup(self, center):
        mask = -1
        for axis, x in zip(self.axes, center, strict=True):
            mask &= axis.get(2 * x, 0)
            if not mask:
                return None
        return self.boxes[mask.bit_length() - 1]

    def store(self, center, width, item):
        if len(width) != len(self.axes) or any(w < 1 or w > 32 for w in width):
            raise ValueError("use overlays for wide boxes")
        lo = tuple(2 * x - w for x, w in zip(center, width, strict=True))
        hi = tuple(2 * x + w for x, w in zip(center, width, strict=True))
        match = -1
        for axis, a, b in zip(self.axes, lo, hi, strict=True):
            overlap = 0
            for x in range(a, b):
                overlap |= axis.get(x, 0)
            match &= overlap
            if not match:
                break
        while match:
            slot = match.bit_length() - 1
            match ^= 1 << slot
            old = self._remove(slot)
            for tile in old.subtract(lo, hi):
                self._add(tile)
        self._add(Tile(lo, hi, item.value, item.variance))
        self.peak = max(self.peak, len(self.boxes))

    def finish_action(self):
        if not self.merge:
            return
        before = len(self.boxes)
        # Unique estimates have no possible match. Avoid sorting them by axis.
        groups = defaultdict(list)
        for tile in self.boxes.values():
            groups[tile.value, tile.variance].append(tile)
        merged = [box for group in groups.values() for box in coalesce(group)]
        if len(merged) == before:
            return
        self.merged += before - len(merged)
        self.axes = [{} for _ in self.axes]
        self.boxes.clear()
        self.free.clear()
        for box in merged:
            self._add(box)
