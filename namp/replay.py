"""Reuse deterministic paths and single-successor operators in direct planning."""

import numpy as np

from .abstraction import apply_support
from .diffusion import ForwardChain
from .direct import DirectModel
from .graph import DEAD, FAIL, GOAL, REPEAT, Row, event_of
from .mapped import MappedModel
from .matrix import label_batch
from .weighted import WeightedUpdates


class ReusingModel(DirectModel):
    """The direct operator has one unit entry per state/action row."""

    def plan_select(self):
        if self.source_exp is not None and self.maxa == 1:
            if self._selection is None:
                chosen = np.zeros(self.n, dtype=int)
                chosen.flags.writeable = False
                self._selection = (None, chosen)
            return self._selection[1]
        return super().plan_select()

    def project_chain(self, planner, lower):
        """Use an already traversed prefix until the coarse policy or stopping rule differs.

        A lower live edge x -> y projects to P(x) -> P(y). It remains a live
        unit edge iff the selected source is x, P(y) is new and not an anchor.
        Do not inherit events, visits, value estimates or terminal witnesses.
        """
        selected = self.plan_select()
        chain = ForwardChain(self.root)
        if self.regions.anchor(self.points[self.root]) is None:
            # Matrix projection groups are a partition of the lower row indices.
            ids = [None] * len(self.lower_selected_rows)
            for i, children in enumerate(self.groups):
                for child in children:
                    ids[child] = i
            current = self.root
            layers = lower["layers"]
            for src, dst in zip(layers, layers[1:]):
                x = next(iter(src))
                if self.rows[current][selected[current]].action[1] != x:
                    break
                y = next(iter(dst))
                following = ids[y]
                if (
                    following in chain.arrivals
                    or self.regions.anchor(self.points[following]) is not None
                ):
                    break
                chain.layers.append(chain.mass)
                chain.mass = dst if following == y else {following: 1.0}
                chain.arrivals[following] = 1.0
                current = following

        reused = len(chain.layers)
        # Includes the last edge: an outside fine target can become a known
        # coarse point. Resolution at the new scale must be authoritative.
        for _ in range(reused, planner.c.depth):
            if not chain.mass:
                break
            chain.advance(self, selected)
        result = chain.save(planner, self, selected)
        planner.metrics["coarse_prefix_reused"] += reused
        planner.metrics["coarse_suffix_expanded"] += len(chain.layers) - reused
        planner.metrics["chain_expanded_nodes"] -= reused
        return result

    def advance_matrix(self, chain, selected, admit):
        """Unit-mass sparse matrix product: gather its only active column."""
        i = next(iter(chain.mass))
        if len(chain.layers) == 1:
            point = self.points[i]
            value = self.regions.anchor(point)
            if value is not None:
                chain.events[self.regions._stop(point, value, chain, 1.0)] += 1.0
                chain.mass = {}
                return
        j = int(selected[i])
        ((target, weight, front, token),) = self.transitions(i, j)
        if token is not None:
            chain.anchors.add(token)
        elif target == GOAL:
            chain.anchors.update(self.rows[i][j].anchors)
        front = front or {}
        added = admit(self, [(i, target, 1.0, weight, front)]) if admit is not None else {}
        kind, key = target
        dst = key if kind == "known" else added.get(key) if kind == "unknown" else None
        chain.mass = {}
        if dst is None:
            chain._stop(target, 1.0, weight, front, chain.seen_unknown)
        elif dst in chain.arrivals:
            chain.events[REPEAT] += 1.0
        else:
            chain.front.update(front)
            chain.mass = {dst: 1.0}
            chain.arrivals[dst] = 1.0

    def single_variance(self, i, row, prior, decay):
        # The validation law is the physical law. Keep the rounding residue
        # of the generic second moment, even for one deterministic successor.
        ((lab, h),) = row.prob
        flag = event_of(lab)
        discount = decay**h
        if flag is None:
            k = self.destination(i, lab)
            boundary = self.stopped_boundary(self.point_ix.get(k))
            base, var = (
                (boundary, 0.0) if boundary is not None else self.regions.moments(k, prior)
            )
            value = discount * base + row.rewards.get((lab, h), 0.0)
        else:
            var = 0.0 if flag in (GOAL, FAIL, DEAD) else prior
            value = discount * (int(flag == GOAL) - int(flag == FAIL))
        spread = max(0.0, value**2 - value * value)
        return discount**2 * var + spread + prior * (1 - row.support) ** 2


def projected_rows(planner, signature):
    """Build the common train/validation law once per distinct projection."""
    choices = []
    for i, dest, h, reward, anchors, samples in signature:
        law = {(dest, h): 1.0}
        rewards = {}
        cost = 0.0
        if event_of(dest) is None:
            changed = sum(abs(d) >= planner.c.effect_threshold for d in dest[1])
            cost = planner.c.effect * (1 - planner.gamma) * (changed / len(dest[1]))
            if reward is not None:
                rewards[dest, h] = reward
        choices.append(
            Row(
                action=("abstract", i),
                prob=law,
                validation=law,
                coefficient={dest: 0.0 if dest == DEAD else planner.layer_decay**h},
                cost=cost,
                front={},
                anchors=set(anchors) if event_of(dest) == GOAL else set(),
                rewards=rewards,
                samples=samples,
                raw=law,
                raw_validation=law,
            )
        )
    if len(choices) > 1:
        apply_support(planner.c, choices)
    return choices


class ReusingUpdates(WeightedUpdates):
    """One instance per decision. Never share controls or scores across backups."""

    model_type = ReusingModel

    def __init__(self):
        super().__init__()
        self.priors = {}

    def begin(self):
        super().begin()
        self.candidates = {}

    def cached_prior(self, planner, matrix, heads):
        # A decision has a frozen C. Ranking still runs on the current PUCT node.
        key = (
            matrix.shape,
            matrix.dtype.str,
            matrix.indices.dtype.str,
            matrix.indptr.dtype.str,
            matrix.indptr.tobytes(),
            matrix.indices.tobytes(),
            matrix.data.tobytes(),
            tuple(heads.tolist()),
        )
        if key not in self.priors:
            self.priors[key] = planner.C.prior(matrix, heads=heads)
        else:
            planner.metrics["prior_reused"] += 1
        return self.priors[key].clone()

    def bucket(self, planner, projection, children, build):
        # A direct coarse row carries a relative increment, no physical
        # locations or frontier handles. Match the entire ordered group:
        # support and cost also depend on its neighboring choices.
        signature = []
        for i in children:
            source = projection.lower.rows[i]
            ((lab, h),) = source.prob
            dest = projection.label(i, lab)
            if event_of(dest) is None and not any(dest[1]):
                dest = DEAD
            reward = source.rewards.get((lab, h))
            signature.append((i, dest, h, reward, source.anchors, source.samples))
        key = tuple(signature)
        if key in self.direct:
            planner.metrics["projected_rows_reused"] += len(children)
        else:
            self.direct[key] = projected_rows(planner, key)
        return self.direct[key]

    def representatives(self, planner, source):
        if source in self.candidates:
            planner.metrics["candidate_block_hits"] += 1
            return self.candidates[source].copy()
        if source not in self.blocks:
            self.prepare_block(planner, source)
        rows = super().representatives(planner, source)
        # fine.model may append a pinned action to the returned list.
        self.candidates[source] = rows.copy()
        return rows

    def prepare_block(self, planner, source):
        actions = planner.actions
        neutral = (0.0,) * len(actions[0])
        if neutral not in actions:
            return
        sim = planner.boundary
        self.predict(planner, source, actions)
        handles = [self.targets[source, a] for a in actions]
        edges = label_batch(sim, sim.point(source), handles)
        impacts = [None] * len(actions)
        if planner.c.effect:
            idle = sim.local(self.targets[source, neutral])
            impacts = np.mean(
                np.abs(np.asarray([sim.local(t) for t in handles]) - idle)
                >= planner.c.effect_threshold,
                axis=1,
            )
        self.blocks[source] = [
            self.assemble(planner, (source, a), t, edge, impact)
            for a, t, edge, impact in zip(actions, handles, edges, impacts, strict=True)
        ]


class InterpolatingUpdates(ReusingUpdates):
    """Reuse direct fine work. Coarse graphs can have multiple successors."""

    coarse_model_type = MappedModel

    def bucket(self, planner, projection, children, build):
        # Even a single remaining increment can have fractional mass or be
        # inferred. Keep its provenance, pruning and uncertainty at every scale.
        if any(projection.lower.rows[i].inferred for i in children):
            return build(planner, projection, children)
        return super().bucket(planner, projection, children, build)
