"""Common disturbances, forecast timing, trial accounting and joint spatial priorities."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from benchmarks.flight246 import Measured
from benchmarks.flight251 import cases as previous
from benchmarks.flight252 import ARMS, SCOPES, cases, designs
from experiments.flight252 import make
from namp.horizon import HorizonReview, continuations, pressure, roll, search
from namp.rolling_recovery import Program, programs
from scenarios.flight252 import HorizonFlight


class Flight252Test(TestCase):
    def setUp(self):
        self.env = env = dict(designs())["ar-1"](282101, "forward")
        self.g = g = HorizonFlight(env)
        env.begin()
        g.observe(env.s, None)
        for _ in range(2):
            x = env.s.copy()
            x[6:9] += [0.2, -0.25, 0.12]
            g.observe(x, env.s)

    def test_strata(self):
        rows = [r for s in range(8) for r in cases(s)]
        prior = {r[2] for s in range(8) for r in previous(s)}
        self.assertEqual(len(rows), 960)
        self.assertEqual(len({(n, s, t) for n, _, s, t, _ in rows}), 960)
        self.assertFalse(prior.intersection(s for _, _, s, _, _ in rows))
        for shard in range(8):
            for _, _, s, _, arms in cases(shard):
                self.assertEqual((s - 1) % 2, shard % 2)
                self.assertCountEqual(arms, ARMS)
        self.assertEqual(sum(len(s) for _, s in SCOPES), 240)
        for name, cls in designs():
            e = cls(282101, "forward")
            self.assertEqual(bool(np.any(e.wind)), not name.startswith("calm"))

    def test_shared_prefix_and_physical_residual(self):
        env, g = self.env, self.g
        self.assertGreater(g.rho, 0)
        f = Program((0.0,) * 5, 1)
        w = g.means(5)
        bound = env.calls
        r, n = roll(env, g, [env.s] * 2, [f, f], np.stack((w, w)))
        self.assertEqual(n, env.calls - bound)
        self.assertEqual(n, r[0].steps)
        state = env.s.copy()
        for i in range(n):
            u = f.action(g, state, i)
            state = env.predict_many([state], [u])[0]
            if not i:
                np.testing.assert_array_equal(state, r[0].nominal)
            state[6:9] += g.rho ** (i + 1) * g.previous
        for path in r:
            np.testing.assert_allclose(path.state, state, atol=1e-14)
        env.step(r[0].first)
        np.testing.assert_allclose(env.s[6:9] - r[0].nominal[6:9], env.wind[0], atol=1e-14)

    def test_branch_from_shared_kick(self):
        e, g = self.env, self.g
        left = 10
        plans = list(programs(left, 0.0, 0.0))[:2]
        paths, _ = roll(e, g, [e.s] * 2, plans, np.zeros((2, left, 3)))
        start = e.calls
        _, rec = pressure(e, g, paths, False, left)
        self.assertEqual(rec["calls"], e.calls - start)
        self.assertGreater(rec["extra"], 0)
        for j, r in enumerate(paths):
            for i, wind in enumerate(g.paired_wind(e.s, left, False)):
                x = r.nominal.copy()
                x[6:9] += wind[0]
                tail = plans[j].advance()
                alts = list(
                    dict.fromkeys(continuations(g, x, left - 1, plans[1 - j].advance()))
                )

                def outcome(f):
                    y = x.copy()
                    for k in range(f.remaining):
                        y = e.predict_many([y], [f.action(g, y, k)])[0]
                        y[6:9] += wind[k + 1]
                        if e.event(y):
                            break
                    return e.event(y)

                primary = outcome(tail)
                self.assertEqual(rec["events"][2 * j + i], primary)
                hits = 0 if primary == 1 else sum(outcome(a) > 0 for a in alts if a != tail)
                self.assertEqual(rec["reserves"][2 * j + i], hits)

    def test_no_future_and_charges(self):
        env, g = self.env, self.g
        charges = []
        start = env.calls
        _, a = search(env, g, None, 0.2, charge=charges.append)
        self.assertEqual(a["calls"], sum(charges))
        self.assertEqual(env.calls - start, sum(charges))
        self.assertEqual(env.steps, 0)
        env.resample_future(54321)
        _, b = search(env, g, None, 0.2)
        self.assertEqual(a, b)

    def test_progress_order_keeps_mass(self):
        p = SimpleNamespace(
            window=SimpleNamespace(origin=(0.0, 0.0)),
            audit={"spatial": [0, 0]},
            guidance=SimpleNamespace(progress=lambda x, g, k, w: k),
        )
        m = Counter({0.0: 0.45, 0.2: 0.35, 0.4: 0.20})
        ranked = HorizonReview().admission_order(p, None, m)
        self.assertEqual(ranked[0][0], 0.2)
        self.assertEqual(dict(ranked), dict(m))
        self.assertEqual(p.audit["spatial"], [0, 1])

    def test_joint_discovery_and_rolling(self):
        e = self.env
        p = make(e.seed, e, "R252", Measured)
        p.fine, p.coarse, p.span, p.span2 = [], [], 0.0, 0.0
        e.begin()
        d = p.plan()
        self.assertGreaterEqual(len(d.passes), 3)
        self.assertTrue(d.credits)
        self.assertTrue(all(c.matrix.shape[1] == 15 for c in d.credits))
        self.assertIn("spatial", p.audit)
        p.execute(d)
        e.begin()
        d = p.plan()
        self.assertIn("forecast", p.audit)
        self.assertEqual(p.audit["forecast"]["calls"], e.calls - e.steps - e.start_calls)
        expected = d.verification["expected"].copy()
        p.execute(d)
        np.testing.assert_allclose(e.s[6:9] - expected[6:9], e.wind[1], atol=1e-14)
