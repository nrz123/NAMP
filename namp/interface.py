"""Directed coarse face tests on a fixed grid. No projection of chain laws."""

from collections import Counter
from functools import partial

from .anchor_decay import AnchorDecay
from .coordinates import FineFrame
from .diffusion import ForwardChain
from .fixed_grid import GridRules, JointField
from .graph import DEAD, FAIL, GOAL, PRUNED, Row, discounted_coefficients, move
from .recursive import _center_handle
from .soft_policy import FineMixed, MixedModel, SoftPolicy, SoftUpdates
from .value_input import ValuePriorC

LIVE = "live"


class LimitedLayers:
    def advance_matrix(self, chain, selected, admit):
        super().advance_matrix(chain, selected, admit)
        # Re-evaluation on the completed graph can change arrival times.
        limit = self.rules.limit(len(chain.layers))
        if len(chain.mass) > limit:
            ranked = sorted(chain.mass, key=chain.mass.get, reverse=True)
            for i in ranked[limit:]:
                chain.events[PRUNED] += chain.mass.pop(i)
                del chain.arrivals[i]


class FineGrid(LimitedLayers, FineMixed):
    def action_vectors(self, i):
        return [self.regions.action(self, i, row) for row in self.rows[i]]


class FaceGraph(LimitedLayers, MixedModel):
    value_only = True

    def plan_select(self):
        old = getattr(self, "weights", None)
        chosen = super().plan_select()
        if self.weights is old:
            return chosen
        # Apply the dimension preference once per newly computed policy.
        for i, rows in enumerate(self.rows):
            for j, row in enumerate(rows):
                if row.action[0] == "face":
                    self.weights[i, j] *= 2.0 ** (
                        -min(self.rules.preference * int(self.exp[row.action[1]]), 1000.0)
                    )
        self.weights /= self.weights.sum(axis=1, keepdims=True)
        chosen[:] = self.weights.argmax(axis=1)
        return chosen


def action_row(action, law, decay, samples=1):
    return Row(
        action, law, discounted_coefficients(law, decay), 0.0, {}, set(), law, samples=samples
    )


def face_row(point, dest, axis, sign, results, decay):
    """One draw gets one vote, regardless of how many controls reach dest."""
    n = sum(v is not None for v in results)
    if not n:
        return None
    m = len(results)
    counts = Counter(
        DEAD if v is None else move(point, dest, None if v == LIVE else v) for v in results
    )
    law = {(label, 1): count / m for label, count in counts.items()}
    return action_row(("face", axis, sign, n, m), law, decay, m)


class InterfaceUpdates(SoftUpdates):
    shortlist = False
    model_type = FineGrid
    coarse_model_type = FaceGraph

    def __init__(self):
        super().__init__()
        self.probes = {}
        self.face_cache = {}
        self.rows_cache = {}
        self.draws = {}

    def model(self, planner, *args, **kwargs):
        graph = super().model(planner, *args, **kwargs)
        graph.rules = planner.grid_rules
        return graph

    def assemble(self, planner, key, target, edge, impact):
        sim = planner.boundary
        if not planner.window.contains(sim.env.feat(sim.state(target))):
            planner.metrics["outside_window"] += 1
            edge = (DEAD, 1)
        return super().assemble(planner, key, target, edge, impact)

    def expand(self, planner, weight, *, fine):
        return True

    def admit_fine(self, planner, active, graph, chain, edges):
        arrivals, witnesses = edges.admissions()
        limit = planner.grid_rules.limit(len(chain.layers))
        added = {}
        for point, weight in arrivals.most_common():
            if not weight or point in chain.seen_unknown or not witnesses[point]:
                continue
            if len(added) >= limit:
                planner.metrics["fine_build_budget_omitted_mass"] += weight
                continue
            if not self.expand(planner, weight, fine=True):
                continue
            # Merge the cell's mass but keep an actual arriving physical state.
            (handle, _) = witnesses[point].most_common(1)[0]
            added[point] = graph.n + len(added)
            active.append(handle)
        return added

    def predict(self, planner, source, actions):
        # A continuous candidate can be accompanied by an already cached
        # neutral control. Count actual state/control pairs, not batch size.
        stats = planner.metrics
        before = stats["oracle_samples"]
        super().predict(planner, source, actions)
        phase = (
            "face"
            if self.coarse_started
            else ("fine" if actions is planner.actions or self.shortlist else "continuous")
        )
        stats[phase + "_calls"] += stats["oracle_samples"] - before

    def probe(self, planner, cell):
        """One physical trial block per source fine cell, reused within this decision."""
        if cell in self.probes:
            return self.probes[cell]
        sim = planner.boundary
        out = []
        box = sim.grid.box(cell, (1,) * planner.d)
        if box.volume and planner.window.contains(sim.grid.domain.wrap(box.mid)):
            source = _center_handle(sim, cell)
            if (
                not sim.event(source)
                and planner.regions._anchor(sim.env.feat(sim.state(source))) is None
            ):
                controls = self.face_controls(planner)
                self.coarse_started = True
                try:
                    self.predict(planner, source, controls)
                finally:
                    self.coarse_started = False
                planner.metrics["interface_sources"] += 1
                for action in controls:
                    target = self.targets[source, action]
                    y = sim.env.feat(sim.state(target))
                    if planner.window.contains(y):
                        event = sim.event(target)
                        out.append(
                            (
                                sim.point(target),
                                GOAL if event == 1 else FAIL if event else LIVE,
                            )
                        )
        self.probes[cell] = out
        return out

    def outcomes(self, planner, cell, exp):
        key = cell, exp
        if key not in self.face_cache:
            destinations = {}
            # A possible safe crossing is enough; a failed landing alone is
            # still a transition, carrying its actual negative terminal value.
            for target, event in self.probe(planner, cell):
                dest = planner.window.project(target, exp)
                if dest not in destinations or event == GOAL or destinations[dest] == FAIL:
                    destinations[dest] = event
            self.face_cache[key] = destinations
        return self.face_cache[key]

    def remaining(self, planner):
        return planner.remaining_calls(planner.boundary.env)

    def allowance(self, planner):
        cfg = planner.c
        passes = cfg.value_iterations + cfg.root_extra_iterations - self.iteration - 1
        nodes = 1 + sum(planner.grid_rules.limit(i + 1) for i in range(cfg.depth))
        controls = len(planner.actions)
        reserve = 1 + passes * nodes * (controls + 1)
        return self.remaining(planner) - reserve

    def face_controls(self, planner):
        return planner.actions

    def affordable(self, planner, point, exp):
        """Reserve room for the remaining fine passes and final blended control.

        Check a whole node, including all its m-draw faces, before taking a
        single sample. An omitted node remains an external regional query.
        """
        key = point, exp
        if key in self.rows_cache or not hasattr(planner, "remaining_calls"):
            return True
        view = planner.regions.view(exp)
        if view.anchor(point) is not None:
            return True
        if key not in self.draws:
            self.draws[key] = list(planner.window.faces(point, exp, view))
        needed = {
            cell for *_, draws in self.draws[key] for cell in draws if cell not in self.probes
        }
        if not needed:
            return True
        if len(self.face_controls(planner)) * len(needed) <= self.allowance(planner):
            return True
        planner.metrics["interface_budget_skips"] += 1
        return False

    def available_directions(self, planner, exp, directions):
        fine = planner.boundary.point(planner.plan_root)
        result = []
        for direction in directions:
            scale = tuple(map(int, exp + direction))
            root = planner.window.project(fine, scale)
            result.append(self.affordable(planner, root, scale))
        return result

    def rows_at(self, planner, point, exp):
        # The window, physical grid, controls and sample seed stay fixed across
        # value iterations. Only the policy and regional values change.
        key = point, exp
        if key not in self.rows_cache:
            self.rows_cache[key] = self._sample(planner, point, exp)
        return self.rows_cache[key]

    def _sample(self, planner, point, exp):
        view = planner.regions.view(exp)
        fixed = view.anchor(point)
        if fixed is not None:
            event = GOAL if fixed > 0 else FAIL
            return [action_row(("absorbed",), {(event, 1): 1.0}, planner.layer_decay)]
        faces = self.draws.get((point, exp))
        if faces is None:
            faces = planner.window.faces(point, exp, view)
        rows = self.sample_faces(planner, point, exp, faces)
        return rows or [action_row(("stopped",), {(DEAD, 1): 1.0}, planner.layer_decay)]

    def ballots(self, planner, exp, faces):
        for axis, sign, dest, draws in faces:
            yield (
                axis,
                sign,
                dest,
                [self.outcomes(planner, cell, exp).get(dest) for cell in draws],
            )

    def sample_faces(self, planner, point, exp, faces):
        rows = []
        for axis, sign, dest, votes in self.ballots(planner, exp, faces):
            row = face_row(point, dest, axis, sign, votes, planner.layer_decay)
            planner.metrics["interfaces"] += 1
            planner.metrics["interface_draws"] += len(votes)
            if row is not None:
                planner.metrics["interface_hits"] += row.action[3]
                planner.metrics["connected_faces"] += 1
                rows.append(row)
        return rows

    def root_rows(self, planner, point, exp):
        return self.rows_at(planner, point, exp)

    def admitted_rows(self, planner, graph, edges, point, exp):
        return self.rows_at(planner, point, exp)

    def admission_order(self, planner, graph, masses):
        return masses.most_common()

    def partition_model(self, planner, lower, exp):
        """Every scale samples the original grid, even for cells absent from the finer chain."""
        sim = planner.boundary
        root = planner.window.project(sim.point(planner.plan_root), exp)
        points, rows = [root], [self.root_rows(planner, root, exp)]
        chain = ForwardChain(0)

        def admit(graph, edges):
            masses, _ = edges.admissions()
            limit = planner.grid_rules.limit(len(chain.layers))
            added = {}
            for key, weight in self.admission_order(planner, graph, masses):
                if weight > 0 and key not in chain.seen_unknown and len(added) < limit:
                    if not self.expand(planner, weight, fine=False):
                        continue
                    if not self.affordable(planner, key, exp):
                        continue
                    # Charge this node before checking the next sibling.
                    rows.append(self.admitted_rows(planner, graph, edges, key, exp))
                    added[key] = len(points)
                    points.append(key)
            return added

        for depth in range(planner.c.depth + 1):
            graph = self.model(
                planner,
                [(k,) for k in points],
                rows.copy(),
                exp,
                points.copy(),
                source_exp=lower.exp,
            )
            graph.lower_selected_rows = tuple(r.row_id for r in lower.rows)
            planner.attach_values(graph)
            if depth == planner.c.depth:
                break
            chain.advance(graph, graph.plan_select(), admit)
            if not chain.mass:
                break
        planner.metrics["abstract_models_built"] += 1
        planner.metrics["abstract_rows_built"] += sum(map(len, rows))
        return graph


def use_fixed_grid(planner, rules: GridRules, decay=AnchorDecay()):
    """Configure before the first decision. Preserve C coefficients and PUCT identities."""
    b = planner.boundary
    if len(rules.radii) != planner.d:
        raise ValueError("one radius per state dimension required")
    if planner.engine != "direct" or b.b is not None or not hasattr(planner.c, "unknown_std"):
        raise ValueError("fixed grid needs the direct physical regional risk planner")
    if planner.plan_root is not None or planner.memory.field is not None:
        raise ValueError("configure the fixed grid before planning")
    b.frame = FineFrame(b.frame.h, b.env.feat(b.env.s))
    b._points.clear()
    b._local.clear()
    b.exact_nodes = False
    planner.center_on_state = False
    planner.translation_axes = ()
    planner.grid_rules = rules
    planner.memory.anchor_decay = decay
    planner.memory.field_type = partial(JointField, unknown_variance=planner.c.unknown_std**2)
    planner.updates_factory = InterfaceUpdates
    planner.soft_policy = getattr(planner, "soft_policy", None) or SoftPolicy()
    planner.filter_self_loops = True
    prior = ValuePriorC(planner.d, planner.c.c_window, planner.c.seed)
    prior.restore_weights(planner.C.checkpoint_weights())
    planner.C = prior
    return planner
