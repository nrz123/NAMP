"""Incremental NAMP with a single trajectory-local field of regional estimates."""

from dataclasses import replace

from .anchor_decay import AnchorDecay
from .config import Config
from .coordinates import FineFrame
from .direct import DirectUpdates
from .incremental import IncrementalPlanner, Updates
from .inheritance import geometry
from .mapped import MappedField, MappedUpdates
from .matrix import MatrixUpdates
from .regions import RegionField
from .replay import InterpolatingUpdates, ReusingUpdates
from .reuse import CachedUpdates
from .weighted import ActionBlend, WeightedUpdates

# Each engine selects its update implementation once, before the first decision.
_ENGINES = {
    "reference": Updates,
    "matrix": MatrixUpdates,
    "fast": MatrixUpdates,
    "cached": CachedUpdates,
    "batch": CachedUpdates,
    "mapped": MappedUpdates,
    "direct": DirectUpdates,
}


class RegionalMemory:
    """Bind graph coordinates to the field, without materializing another value table."""

    def __init__(
        self,
        anchors,
        legacy_regions=False,
        negative_intersection=False,
        *,
        replay_r209=False,
        anchor_decay=AnchorDecay(),
    ):
        self.replay_r209 = replay_r209
        self.anchors = tuple(anchors)
        self.anchor_decay = anchor_decay
        self.legacy_regions = legacy_regions
        self.negative_intersection = negative_intersection
        self.field = None

    def begin(self):
        # The previous iteration's regional writes remain visible.
        self.mass = {}

    def bind(self, boundary, moving=False):
        # Experiments may set the physical chart after controller initialization.
        if self.field is None or self.field.frame != boundary.frame:
            if self.field is not None and self.field.revision:
                raise ValueError("the physical chart cannot change after regional writes")
            field_type = getattr(self, "field_type", RegionField)
            domain = (
                None if self.legacy_regions else getattr(boundary.env, "state_domain", None)
            )
            self.field = field_type(
                boundary.frame,
                self.anchors,
                getattr(boundary.env, "region_anchor", None),
                self.legacy_regions,
                self.negative_intersection,
                anchor_decay=self.anchor_decay,
                **({"moving": True} if moving else {}),
                **({"replay_r209": True} if self.replay_r209 else {}),
                **({"domain": domain} if domain is not None else {}),
            )
            if self.field.grid is not None:
                boundary.grid = self.field.grid
                # The frame can be overridden after initialization. Re-quantize
                # any handles inspected before the first graph was built.
                boundary._points.clear()
                boundary._local.clear()
            if getattr(self, "indexed", False):
                self.field.start_queries()
        return self.field

    def attach(self, planner, graph):
        # Visits and PUCT retain their original identities. Only the regional
        # geometry used to read/write value is independent of projection path.
        graph.filter_self_loops = getattr(planner, "filter_self_loops", False)
        graph.stopped_value = getattr(planner, "stopped_value", None)
        graph.cache_key = geometry(graph)
        graph.regions = graph.store = planner.regions.view(graph.exp)
        if hasattr(planner, "increment"):
            planner.increment.grid = self.field.grid
        if hasattr(planner.c, "risk_weight"):
            graph.variance = graph.regions.variances


class RegionPlanner(IncrementalPlanner):
    """The full planner with region-based reads, backups and fixed anchors.

    For direct dynamics with ActionBlend, reuse deterministic work within
    each decision by default. Set reuse=False for the R191/R192 reference.
    Set direct_interpolation=True to allow same-scale neighbor laws on
    coarse graphs. Direct fine dynamics and the no-backfill rule still apply.
    Use anchor_decay=None to replay zero initialization of missing cells.
    Set legacy_regions=True only to replay center-based runs through R208.
    Set replay_r209=True only to reproduce the pre-R210 transfer and action rules.
    Set replay_r213=True to restore the pre-R214 direct action rule.
    Set replay_r214=True to keep R214 ranking and zero-valued stopped cells.
    Set negative_intersection=True for conservative failure-box intersection.
    By default the local origin follows the observed state at every decision.
    Use center_on_state=False for historical globally aligned grids.
    Each expanded axis must have reached farther than the proposed cell width.
    Set limit_by_span=False to reproduce R210–R212 direction selection.
    Older regional replay modes retain their original direction tables.
    """

    def __init__(
        self,
        env,
        cfg=Config(),
        *,
        anchors=(),
        anchor_decay=AnchorDecay(),
        engine=None,
        root_only=None,
        control=None,
        reuse=True,
        direct_interpolation=False,
        legacy_regions=False,
        negative_intersection=False,
        replay_r209=False,
        limit_by_span=True,
        center_on_state=True,
        replay_r213=False,
        replay_r214=False,
    ):
        if engine is None:
            engine = "matrix" if cfg.use_b else getattr(env, "regional_engine", "matrix")
        direct = engine == "direct"
        if direct_interpolation and not direct:
            raise ValueError("direct_interpolation requires direct dynamics")
        if control is not None and not direct:
            raise ValueError("control selection requires direct dynamics")
        if direct and cfg.use_b:
            raise ValueError("direct planning requires a physical dynamics oracle")
        if engine not in _ENGINES:
            raise ValueError("unknown regional planning engine")
        self.engine = engine
        self.direct_interpolation = direct_interpolation
        self.updates_factory = _ENGINES[engine]
        self.action_blend = None
        if root_only is not None:
            self.fit_root_only = root_only
        if direct:
            self.root_predictions = {}
            if control is None and cfg.fit:
                control = ActionBlend()
            if isinstance(control, ActionBlend):
                cfg = replace(cfg, fit=False)
                self.action_blend = control
                self.updates_factory = WeightedUpdates
                if reuse:
                    self.updates_factory = (
                        InterpolatingUpdates if direct_interpolation else ReusingUpdates
                    )
            elif control not in (None, "legacy_fit"):
                raise ValueError("invalid direct control rule")

        super().__init__(env, cfg)
        self.memory = RegionalMemory(
            anchors,
            legacy_regions,
            negative_intersection,
            replay_r209=replay_r209,
            anchor_decay=anchor_decay,
        )
        self.memory.indexed = engine != "reference"
        if engine in ("mapped", "direct"):
            self.memory.field_type = MappedField

        # Older replays keep the chart, action selection and boundary of their round.
        self.replay_escape = legacy_regions or replay_r209
        self.center_on_state = center_on_state and not self.replay_escape
        self.limit_by_span = limit_by_span and not self.replay_escape
        old_ranking = self.replay_escape or replay_r213
        self.filter_self_loops = self.rerank_blend = direct and not old_ranking
        self.stopped_value = None if old_ranking or replay_r214 else -1.0

    def _center_chart(self):
        b = self.boundary
        frame = FineFrame(b.frame.h, b.env.feat(b.env.s))
        if b.frame == frame:
            return
        field = self.regions
        field.recenter(frame)
        b.frame = frame
        b.grid = field.grid
        b._local.clear()
        b._points.clear()
        # A local index can identify a different physical region after moving.
        # Rebuild cell caches, retaining exact states and observed transitions.
        for table in (
            self.raw,
            self.sample_banks,
            self.local_residual,
            self.offsets,
            self.anchor_ids,
            self.visits,
            self.observations,
            self.source_visits,
        ):
            table.clear()
        for source, _, _ in self.observed_transitions:
            self.observations[b.point(source)] += 1

    def plan(self, *, alternative_level=None):
        if self.center_on_state:
            self._center_chart()
        grid = self.regions.grid
        if grid is not None:
            self.scale_limits = grid.caps(self.c.max_exp)
        if hasattr(self, "grid_rules"):
            from .fixed_grid import Window

            self.window = getattr(self, "window_type", Window)(self)
            self.scale_limits = self.window.limits
        if self.engine == "direct":
            self.root_predictions.clear()
        if self.engine != "reference":
            self.regions.start_queries()
            self.boundary._event_cache = {}
        try:
            return super().plan(alternative_level=alternative_level)
        finally:
            self.boundary._event_cache = None
            if self.engine in ("mapped", "direct"):
                self.regions.release_queries()

    def execute(self, decision):
        event = super().execute(decision)
        # One field survives all real actions and feedback windows. Only
        # successful execution can advance this boundary, never a speculative plan.
        self.metrics["regions_pruned"] += self.regions.finish_action()
        return event

    @property
    def regions(self):
        return self.memory.bind(self.boundary, self.center_on_state)
