"""Fixed-grid planning with stationary joint physics and controlled admission."""

from dataclasses import dataclass
from math import prod

from .dynamics import TranslationCache
from .interface import InterfaceUpdates


@dataclass(frozen=True)
class Expansion:
    # First-arrival mass is aggregated across all incoming controls and
    # directions. On the coarse graph it already includes desire and n/m.
    fine_floor: float = 0.0
    face_floor: float = 0.0

    def __post_init__(self):
        if not all(0 <= x < 1 for x in (self.fine_floor, self.face_floor)):
            raise ValueError("expansion thresholds must be probabilities in [0, 1)")


class ReusingInterfaces(InterfaceUpdates):
    """Keep admission costs separate from the real, metered oracle cost."""

    saved = 0

    def remaining(self, planner):
        # Preserve the structure of the original search under its call cap.
        # Extra models can otherwise spend the savings and change the action.
        return super().remaining(planner) - self.saved

    def affordable(self, planner, point, exp):
        # C/PUCT asks about many prospective scales that are never chosen.
        # A face sample is a fine cell inside the source box. If *every*
        # such draw would fit, defer random sampling until the scale is used.
        if (point, exp) not in self.rows_cache and hasattr(planner, "remaining_calls"):
            ranges = planner.window.intervals(point, exp)
            if ranges:
                count = min(
                    2 * len(exp) * planner.grid_rules.samples,
                    prod(hi - lo + 1 for lo, hi in ranges),
                )
                if count * len(self.face_controls(planner)) <= self.allowance(planner):
                    planner.metrics["deferred_face_draws"] += 1
                    return True
        return super().affordable(planner, point, exp)

    def expand(self, planner, weight, *, fine):
        rule = planner.expansion
        if weight >= (rule.fine_floor if fine else rule.face_floor):
            return True
        # Leave the destination external. No renormalization, fake zero
        # connectivity, or modification of the immutable anchor values.
        phase = "fine" if fine else "face"
        planner.metrics[phase + "_skips"] += 1
        planner.metrics[phase + "_skipped_mass"] += weight
        return False

    def predict(self, planner, source, actions):
        sim, stats = planner.boundary, planner.metrics
        if self.coarse_started:
            # Only the full dynamics are shared. probe() will classify the
            # reconstructed successor against *this* origin and window.
            self.motion = planner.interface_motion
        elif source == planner.plan_root and not sim.env.steps and actions is planner.actions:
            if sim.state(source).tobytes() == getattr(sim, "initial_state", None):
                for a in actions:
                    if (source, a) not in self.targets and a in sim.initial_predictions:
                        handle = sim.register(sim.initial_predictions[a])
                        self.targets[source, a] = planner.root_predictions[a] = handle
                        stats["calibration_hits"] += 1
                        self.saved += 1
                sim.prepare_points(planner.root_predictions.values())
        translated = stats["translated_predictions"]
        super().predict(planner, source, actions)
        self.saved += stats["translated_predictions"] - translated


def reuse_interfaces(planner, axes, expansion=Expansion()):
    """Opt in only for stationary predictions over this trajectory."""
    if planner.updates_factory is not InterfaceUpdates or planner.plan_root is not None:
        raise ValueError("configure a new fixed-grid planner before its first decision")
    motion = TranslationCache(planner.boundary, axes)
    planner.interface_motion = motion
    planner.translation_axes = motion.axes
    planner.translation_scope = "coarse"
    planner.expansion = expansion
    planner.updates_factory = ReusingInterfaces
    return planner
