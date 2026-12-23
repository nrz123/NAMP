"""Optional disjoint snapshot in global feature coordinates, off the search path."""

from .partition import Tile, coalesce


class WorldPartition:
    def __init__(self, field):
        self.domain = field.grid.domain
        tiles = []
        records = sorted(
            (v.revision, v) for table in field._boxes.values() for v in table.values()
        )
        for _, record in records:
            for lo, hi in field.grid.pieces(record.box):
                keep = []
                for old in tiles:
                    if all(a < d and c < b for a, b, c, d in zip(old.lo, old.hi, lo, hi)):
                        keep.extend(old.subtract(lo, hi))
                    else:
                        keep.append(old)
                keep.append(Tile(lo, hi, record.value, record.variance))
                tiles = keep
        self.boxes = dict(enumerate(coalesce(tiles)))
        self.merged = len(tiles) - len(self.boxes)

    def lookup(self, feature):
        x = self.domain.wrap(feature)
        if self.domain.contains(x):
            for tile in self.boxes.values():
                if all(
                    a <= v < b or v == b and interval is not None and b == interval[1]
                    for a, b, v, interval in zip(
                        tile.lo, tile.hi, x, self.domain.intervals, strict=True
                    )
                ):
                    return tile
        return None
