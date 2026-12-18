"""Fine-only deterministic dynamics interface.

Physical states are encapsulated here. Planner graph
keys are integer grid vertices; only opaque witness handles leave this module.
A witness's continuous feature and all B inputs/outputs use finest grid units.
"""

import numpy as np

from .coordinates import FineFrame, nearest_vertex
from .models import FrozenB, action_widths, adaptive_precision


class FineDynamics:
    def __init__(self, env, cfg, rng):
        self.env = env
        self._states = {}
        self._points = {}
        self._local = {}
        self._identities = {}
        self.b = None
        s = env.s.copy()
        S = []
        A = []
        Y = []
        for i in range(cfg.warmup):
            a = (
                np.asarray(env.actions[i % len(env.actions)])
                if i % 2
                else rng.uniform(-1, 1, len(env.actions[0]))
            )
            y = env.step(a) if cfg.use_b else env.predict(s, a)
            S.append(env.feat(s))
            A.append(a)
            Y.append(env.feat(y))
            s = y
            if env.event(y):
                s = env.reset(cfg.seed + i + 1) if cfg.use_b else env.s.copy()
        h, self.precision = adaptive_precision(S, A, Y)
        if not cfg.use_b:
            outcomes = [env.feat(env.predict(env.s, a)) for a in env.actions]
            h = action_widths(h, outcomes)
        self.frame = FineFrame(h, np.min(np.asarray(S), axis=0))
        if cfg.use_b:
            # Fit only AFTER geometry is selected: B learns LOCAL displacement.
            S = np.asarray([self.frame.local(x) for x in S])
            Y = np.asarray([self.frame.local(y) for y in Y])
            A = np.asarray(A)
            cut = max(4, int(0.8 * len(S)))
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

    def local(self, handle):
        if handle not in self._local:
            x = self.frame.local(self.env.feat(self._states[handle]))
            x.flags.writeable = False
            self._local[handle] = x
        return self._local[handle]

    def point(self, handle):
        if handle not in self._points:
            self._points[handle] = nearest_vertex(self.local(handle))
        return self._points[handle]

    def event(self, handle):
        return self.env.event(self._states[handle])

    def score(self, handle):
        return self.env.score(self._states[handle])

    def realize(self, local):
        x = self.frame.physical(local)
        s = self.env.feature_to_state(x)
        actual = self.frame.local(self.env.feat(s))
        if not np.allclose(actual, local, atol=1e-8, rtol=0.0):
            return None
        return self.register(s)

    def transition(self, handle, action, correction=None):
        """One deterministic transition; B and correction use local units."""
        if self.b is not None:
            y = self.b.predict(self.local(handle), np.asarray(action, float))
            if correction is not None:
                y = y + correction
            s = self.env.feature_to_state(self.frame.physical(y))
        else:
            s = self.env.predict(self._states[handle], np.asarray(action, float))
        return self.register(s)

    def step(self, action):
        return self.register(self.env.step(np.asarray(action, float)))
