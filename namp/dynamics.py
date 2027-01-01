"""Fine-only deterministic dynamics interface.

Physical states are encapsulated here. Planner graph
keys default to integer vertices. Exact planning uses unrounded physical features.
A witness's continuous feature and all B inputs/outputs use finest grid units.
"""

import numpy as np

from .coordinates import FineFrame, integer_vector, nearest_vertex
from .models import FrozenB, action_widths, adaptive_precision


def graph_node(boundary, handle):
    """Legacy boundaries provide only a lattice address."""
    if getattr(boundary, "exact_nodes", False):
        return boundary.node(handle)
    return boundary.point(handle)


class FineDynamics:
    def __init__(self, env, cfg, rng):
        self.env = env
        self.grid = None
        # 同一连续状态只登记一次，用整数 handle 引用。多个 handle 可能量化到同一格点。
        self._states = {}
        self._points = {}
        self._local = {}
        self._identities = {}
        self.b = None
        self._event_cache = None
        s = env.s.copy()
        S = []
        A = []
        Y = []
        # 预热时交替使用随机动作和代表动作，记录出发特征 S、动作 A、后继特征 Y。
        for i in range(cfg.warmup):
            a = (
                np.asarray(env.actions[i % len(env.actions)])
                if i % 2
                else rng.uniform(-1, 1, len(env.actions[0]))
            )
            # 有精确动力学时只试算。训练 B 时需要真实样本，预热结束后会重置环境。
            y = env.step(a) if cfg.use_b else env.predict(s, a)
            S.append(env.feat(s))
            A.append(a)
            Y.append(env.feat(y))
            s = y
            if env.event(y):
                s = env.reset(cfg.seed + i + 1) if cfg.use_b else env.s.copy()
        # h 是逐维选出的初始格长。精确模式下还会根据代表动作的后继间距限制格长。
        h, self.precision = adaptive_precision(S, A, Y)
        if not cfg.use_b:
            # A stationary environment may opt in to retaining the physical
            # outcomes already paid for during precision calibration. Never use
            # feature vectors as a substitute for the full successor state.
            if getattr(env, "retain_calibration", False):
                self.initial_state = env.s.tobytes()
                self.initial_predictions = {
                    tuple(a): env.predict(env.s, a).copy() for a in env.actions
                }
                outcomes = [env.feat(self.initial_predictions[tuple(a)]) for a in env.actions]
            else:
                outcomes = [env.feat(env.predict(env.s, a)) for a in env.actions]
            h = action_widths(h, outcomes)
        # Initial calibration chart. The B model always keeps this training chart.
        self.frame = FineFrame(h, np.min(np.asarray(S), axis=0))
        self.model_frame = self.frame
        if cfg.use_b:
            # 格长和原点确定后，先把起点、终点换算到相同的细格坐标系。
            S = np.asarray([self.frame.local(x) for x in S])
            Y = np.asarray([self.frame.local(y) for y in Y])
            A = np.asarray(A)
            cut = max(4, int(0.8 * len(S)))
            # B 在初始化时学习以细格长为单位的位移。留出的尾部样本用于计算误差。
            self.b = FrozenB().fit(S[:cut], A[:cut], Y[:cut], cfg.seed)
            errors = [self.b.predict(x, a) - y for x, a, y in zip(S[cut:], A[cut:], Y[cut:])]
            e = np.asarray(errors)
            self.b.validation = dict(
                n=len(errors),
                displacement_rmse=float(np.sqrt(np.mean(e**2))),
                coordinate_units="finest_grid_length",
                model="deterministic_delta_regressor",
            )
            env.reset(cfg.seed + 999)

    def validate_translation(self, axes):
        """Check against the scene's declared symmetry, never infer it from a grid."""
        axes = tuple(axes)
        if not axes:
            return ()
        selected = integer_vector(axes)
        n = len(self.env.s)
        if len(set(selected)) != len(selected) or any(i < 0 or i >= n for i in selected):
            raise ValueError("translation axes must be distinct physical state indices")
        if selected and self.b is not None:
            raise ValueError("translation reuse requires a deterministic physical oracle")
        if not set(selected).issubset(self.env.translation_axes):
            raise ValueError("environment does not declare these translation axes")
        return tuple(sorted(selected))

    def register(self, state):
        state = np.array(state, float, copy=True)
        identity = state.tobytes()
        if identity not in self._identities:
            handle = len(self._states)
            self._identities[identity] = handle
            self._states[handle] = state
        return self._identities[identity]

    def root(self):
        return self.register(self.env.s)

    # Optional immutable witnesses for proposed states. Real observations
    # and geometric starting points continue to use integer handles.
    deferred_type = ()

    def state(self, handle):
        if isinstance(handle, self.deferred_type):
            return handle.point()
        return self._states[handle]

    def local(self, handle):
        if handle not in self._local:
            # 连续格坐标 = (特征 − 原点) / 格长。保留小数供格内采样和 B 使用。
            x = self.frame.local(self.env.feat(self.state(handle)))
            x.flags.writeable = False
            self._local[handle] = x
        return self._local[handle]

    exact_nodes = False

    def node(self, handle):
        """Graph identity, distinct from the spatial address used for coarse search."""
        if self.exact_nodes:
            if isinstance(handle, self.deferred_type):
                return handle.point()
            return tuple(self.env.feat(self.state(handle)).tolist())
        return self.point(handle)

    def point(self, handle):
        if handle not in self._points:
            # 取最近格点后才变成整数坐标。例如 (1.2, 3.7) 对应 (1, 4)。
            local = self.local(handle)
            p = nearest_vertex(local)
            self._points[handle] = p if self.grid is None else self.grid.fine(p, local)
        return self._points[handle]

    def event(self, handle):
        cache = self._event_cache
        if cache is None:
            return self.env.event(self.state(handle))
        if handle not in cache:
            cache[handle] = self.env.event(self.state(handle))
        return cache[handle]

    def prepare_points(self, handles):
        """Quantize a batch of new outcomes in the same chart as point()."""
        ids = list(dict.fromkeys(k for k in handles if k not in self._points))
        if not ids:
            return
        coords = np.asarray([self.env.feat(self.state(k)) for k in ids], dtype=float)
        if coords.shape != (len(ids), len(self.frame.h)) or not np.isfinite(coords).all():
            raise ValueError("invalid batch of physical features")
        local = (coords - self.frame.origin) / self.frame.h
        if not np.isfinite(local).all():
            raise ValueError("nonfinite lattice coordinate")
        local.flags.writeable = False
        rounded = np.floor(local + 0.5)
        if np.max(np.abs(rounded)) < 2**62:
            points = map(tuple, rounded.astype(np.int64).tolist())
        else:
            points = (tuple(map(int, x)) for x in rounded)
        if self.grid is not None:
            points = (self.grid.fine(p, x) for p, x in zip(points, local, strict=True))
        self._points.update(zip(ids, points, strict=True))
        self._local.update(zip(ids, local, strict=True))

    def waypoint_reward(self, handle):
        return self.env.waypoint_reward(self.state(handle))

    def score(self, handle):
        return self.env.score(self.state(handle))

    def realize(self, local):
        x = self.frame.physical(local)
        s = self.env.feature_to_state(x)
        # 检查抽样位置能否还原成有效状态。来回转换不一致时让调用者重新抽样。
        actual = self.frame.local(self.env.feat(s))
        # 两次坐标转换已检查数值有限性，逐维只需比较绝对误差。
        if np.any(np.abs(actual - local) > 1e-8):
            return None
        # 保存还原后的坐标。紧接着检查格点归属时就无需再次调用 feat 和 frame.local。
        handle = self.register(s)
        actual.flags.writeable = False
        self._local.setdefault(handle, actual)
        return handle

    def predict_local(self, handle, action):
        """Run the optional B in its training chart and return current local units."""
        frame = self.model_frame
        if frame == self.frame:
            return self.b.predict(self.local(handle), np.asarray(action, float))
        source = frame.local(self.env.feat(self.state(handle)))
        y = self.b.predict(source, np.asarray(action, float))
        return self.frame.local(frame.physical(y))

    def transition(self, handle, action, correction=None):
        """One deterministic transition; B and correction use local units."""
        if self.b is not None:
            # predict 已把位移加回出发坐标，correction 只补充真实观测到的局部残差。
            y = self.predict_local(handle, action)
            if correction is not None:
                y = y + correction
            s = self.env.feature_to_state(self.frame.physical(y))
        else:
            s = self.env.predict(self.state(handle), np.asarray(action, float))
        return self.register(s)

    def transition_batch(self, sources, actions):
        """Cartesian product in action-major order. Only for explicit physical oracles."""
        if self.b is not None:
            raise ValueError("batch prediction requires a physical oracle")
        states = np.asarray([self.state(h) for h in sources])
        targets = self.env.predict_many(
            np.tile(states, (len(actions), 1)), np.repeat(actions, len(sources), axis=0)
        )
        if targets.shape != (len(actions) * len(sources), states.shape[1]):
            raise ValueError("invalid batch oracle output")
        return [self.register(s) for s in targets]

    def step(self, action):
        return self.register(self.env.step(np.asarray(action, float)))


class TranslationCache:
    """Decision-local physical predictions. Never transfer labels or scores."""

    def __init__(self, sim, axes):
        self.sim = sim
        self.axes = sim.validate_translation(axes)
        if not self.axes:
            raise ValueError("at least one translation axis required")
        self.fixed = [i for i in range(len(sim.env.s)) if i not in self.axes]
        self.index = list(self.axes)
        self.entries = {}

    def predict(self, source, actions, stats):
        sim, env = self.sim, self.sim.env
        x = sim._states[source]
        # Do not round velocities, angles or any other retained component.
        key = x[self.fixed].tobytes()
        bank = self.entries.setdefault(key, {})
        hits, missing = [], []
        for i, action in enumerate(actions):
            (hits if action in bank else missing).append(i)
        result = np.empty((len(actions), len(x)))
        if hits:
            # Accumulate each substep separately, with no intermediate snapping.
            records = [bank[actions[i]] for i in hits]
            values = np.asarray([r[0] for r in records])
            pos = np.broadcast_to(x[self.index], (len(hits), len(self.axes))).copy()
            for change in np.asarray([r[1] for r in records]).swapaxes(0, 1):
                pos += change
            values[:, self.index] = pos
            result[hits] = values
            stats["translated_predictions"] += len(hits)
        if missing:
            controls = np.asarray([actions[i] for i in missing], dtype=float)
            states = np.broadcast_to(x, (len(missing), len(x)))
            targets, steps = env.predict_translations(states, controls, self.axes)
            if (
                targets.shape != states.shape
                or steps.ndim != 3
                or steps.shape[1:] != (len(missing), len(self.axes))
                or not len(steps)
                or not np.isfinite(steps).all()
                or not np.isfinite(targets).all()
            ):
                raise ValueError("invalid translation oracle response")
            result[missing] = targets
            for i, target, changes in zip(missing, targets, steps.swapaxes(0, 1), strict=True):
                bank[actions[i]] = target, changes
            stats["oracle_samples"] += len(missing)
            if len(missing) > 1 and callable(getattr(env, "predict_many", None)):
                stats["batch_launches"] += 1
                stats["batch_queries"] += len(missing)
        return [sim.register(y) for y in result]
