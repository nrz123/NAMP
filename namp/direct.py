"""One physical successor per arriving continuous state and control, no cell draws."""

import numpy as np

from .dynamics import TranslationCache, graph_node
from .graph import DEAD, GOAL, Row, discounted_coefficients, effective_law, event_of
from .mapped import MappedModel, MappedUpdates
from .matrix import MatrixProjection
from .sampling import label


class DirectProjection(MatrixProjection):
    def route(self, index, law):
        # Coarse actions only project existing laws. Never request a fine rebuild.
        return {}


class DirectModel(MappedModel):
    deterministic = True


class DirectUpdates(MappedUpdates):
    """Memoize by exact state handle for one decision, never by its rounded cell."""

    model_type = DirectModel

    def __init__(self):
        super().__init__()
        self.targets = {}
        self.motion = None
        self.coarse_started = False

    def projection(self, lower, scale):
        return DirectProjection(
            lower,
            scale,
            self.labels[tuple(lower.exp), tuple(scale)],
            getattr(self, "grid", None),
        )

    def predict(self, planner, source, actions):
        sim = planner.boundary
        missing = [a for a in dict.fromkeys(actions) if (source, a) not in self.targets]
        if not missing:
            return
        axes = getattr(planner, "translation_axes", ())
        if axes and planner.translation_scope == "coarse" and not self.coarse_started:
            axes = ()
        if axes:
            if self.motion is None:
                self.motion = TranslationCache(sim, axes)
            out = self.motion.predict(source, missing, planner.metrics)
        elif len(missing) > 1 and callable(getattr(sim.env, "predict_many", None)):
            out = sim.transition_batch([source], missing)
            planner.metrics["batch_launches"] += 1
            planner.metrics["batch_queries"] += len(out)
        else:
            out = [sim.transition(source, a) for a in missing]
        if not axes:
            planner.metrics["oracle_samples"] += len(out)
        sim.prepare_points(out)
        for action, target in zip(missing, out, strict=True):
            self.targets[source, action] = target
            if source == planner.plan_root:
                planner.root_predictions[action] = target

    def representatives(self, planner, source):
        if source not in self.blocks:
            self.predict(planner, source, planner.actions)
            self.blocks[source] = [self.row(planner, source, a) for a in planner.actions]
        return self.blocks[source].copy()

    def row(self, planner, source, action):
        key = source, action
        if key in planner.row_cache:
            return planner.row_cache[key]
        sim, cfg = planner.boundary, planner.c
        neutral = (0.0,) * len(action)
        compare = cfg.effect and any(action)
        if key not in self.targets or (compare and (source, neutral) not in self.targets):
            self.predict(planner, source, [action, neutral] if compare else [action])
        target = self.targets[key]
        edge = label(planner, sim.point(source), target)
        return self.assemble(planner, key, target, edge, None)

    def assemble(self, planner, key, target, edge, impact):
        sim, cfg = planner.boundary, planner.c
        source, action = key
        raw = {edge: 1.0}
        law = effective_law(raw, cfg.prune)
        anchors, front, rewards = set(), {}, {}
        event = event_of(edge[0])
        if event == GOAL:
            point = graph_node(sim, target)
            anchors.add(planner.anchor_ids.setdefault(point, len(planner.anchor_ids)))
        elif event is None and (DEAD, 1) not in law:
            # Only regular forward admission uses this exact continuous successor.
            front[edge] = {target: 1.0}
            reward = sim.waypoint_reward(target)
            if reward:
                rewards[edge] = planner.layer_decay * reward
        cost = 0.0
        if cfg.effect and any(action) and (DEAD, 1) not in law:
            if impact is None:
                idle = self.targets[source, (0.0,) * len(action)]
                impact = np.mean(
                    np.abs(sim.local(target) - sim.local(idle)) >= cfg.effect_threshold
                )
            cost = float(cfg.effect * (1 - planner.gamma) * impact)
        # Existing projection/support APIs expect a second law. Alias the same law
        # without another observation, inference pass or independent validation.
        row = Row(
            action=action,
            prob=law,
            coefficient=discounted_coefficients(law, planner.layer_decay),
            cost=cost,
            front=front,
            anchors=anchors,
            validation=law,
            raw=raw,
            raw_validation=raw,
            rewards=rewards,
            validation_rewards=rewards,
            samples=1,
        )
        planner.row_cache[key] = row
        planner.metrics["direct_rows"] += 1
        return row
