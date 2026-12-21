"""Incremental NAMP with a single trajectory-local field of regional estimates."""

from .config import Config
from .incremental import IncrementalPlanner
from .inheritance import geometry
from .regions import RegionField


class RegionalMemory:
    """Bind graph coordinates to the field, without materializing another value table."""

    def __init__(self, anchors):
        self.anchors = tuple(anchors)
        self.field = None

    def begin(self):
        # The previous iteration's regional writes remain visible.
        self.mass = {}

    def bind(self, boundary):
        # Experiments may set the physical chart after controller initialization.
        if self.field is None or self.field.frame != boundary.frame:
            if self.field is not None and self.field.revision:
                raise ValueError("the physical chart cannot change after regional writes")
            self.field = RegionField(
                boundary.frame, self.anchors, getattr(boundary.env, "region_anchor", None)
            )
        return self.field

    def attach(self, planner, graph):
        # Visits and PUCT retain their original identities. Only the regional
        # geometry used to read/write value is independent of projection path.
        graph.cache_key = geometry(graph)
        graph.regions = graph.store = planner.regions.view(graph.exp)
        if hasattr(planner.c, "risk_weight"):
            graph.variance = graph.regions.variances


class RegionPlanner(IncrementalPlanner):
    """The full planner with region-based reads, backups and fixed anchors."""

    def __init__(self, env, cfg=Config(), *, anchors=()):
        super().__init__(env, cfg)
        self.memory = RegionalMemory(anchors)

    @property
    def regions(self):
        return self.memory.bind(self.boundary)
