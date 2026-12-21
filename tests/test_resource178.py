import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.resource178 import FAMILIES, holm, metrics, verify_layers
from benchmarks.resource178_changes import relations
from benchmarks.resource178_replay import specs, strip
from experiments.resource178 import ARMS, LIMITS, allocation, base, layer, planner
from namp import abstraction, frontier, regression
from namp.graph import FAIL, REPEAT, UNKNOWN


class ResourceTest(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(set(ARMS)), 15)
        self.assertEqual([len(x) for x in FAMILIES.values()], [4, 10])
        self.assertEqual(
            set(relations()), set([(a, "A12") for a in ARMS[1:]] + FAMILIES["depth"])
        )
        self.assertEqual(len(set(specs())), 23)
        self.assertEqual(
            (base.CFG.depth, base.CFG.budget, base.CFG.budget_cap, base.CAP), (12, 8, 10, 4000)
        )
        self.assertEqual(LIMITS["A"], (base.CFG.interp_budget,) * 3)

    def test_budget_reset_and_inner_depth(self):
        p = SimpleNamespace(c=base.CFG)
        calls = []
        budgets = []

        def spread(p, g):
            calls.append(p.c.depth)

        def build(p, lower, exp):
            g = SimpleNamespace(exp=exp, source_exp=lower.exp, groups=[])
            caps = p.c
            budgets.append(caps.interp_budget)
            abstraction.diffuse(p, g)
            self.assertIs(p.c, caps)
            return g

        old = frontier.diffuse
        with (
            patch.object(planner, "abstract_model", build),
            patch.object(planner, "diffuse", spread),
            allocation("C48"),
        ):
            for _ in range(2):
                graph = SimpleNamespace(exp=[0] * 3, source_exp=None)
                regression.diffuse(p, graph)
                for i in range(3):
                    graph = planner.abstract_model(p, graph, [i + 1, 0, 0])
                    self.assertEqual(graph.audit_level, i + 1)
                frontier.diffuse(p, graph)
        self.assertEqual(budgets, [8, 16, 32] * 2)
        self.assertEqual(calls, [12, 48, 48, 48, 48] * 2)
        self.assertIs(p.c, base.CFG)
        self.assertIs(frontier.diffuse, old)

    def test_restore_on_error(self):
        p = SimpleNamespace(c=base.CFG)
        real = planner.diffuse
        with (
            patch.object(planner, "diffuse", side_effect=ValueError),
            self.assertRaises(ValueError),
            allocation("D24"),
        ):
            regression.diffuse(p, SimpleNamespace(source_exp=(0, 0, 0)))
        self.assertIs(p.c, base.CFG)
        self.assertIs(real, regression.diffuse)

    def test_interpolated_source(self):
        from benchmarks.horizon_paths import horizon
        from namp.coordinates import FineFrame

        g = dict(
            points=[[0, 0, 0]],
            origin=[None],
            exp=[1, 0, 0],
            root=0,
            rows=[[0, 1, None, None, []]],
            fail=0,
        )
        args = ([dict(exp=[0, 0, 0]), g], FineFrame([1, 1, 1], [0, 0, 0]), (0, 0, 0))
        with self.assertRaises(AssertionError):
            horizon(*args)
        v = horizon(*args, allow_inferred_root=True)
        self.assertEqual((v["direct"], v["aligned"], v["reason"]), (0, 0, "interpolated"))

    def test_gap_change(self):
        from benchmarks.resource178_changes import response

        def log(x):
            return dict(j=0, rows=[dict(q=v, A=v, cmd=i) for i, v in enumerate(x)])

        ref = log([2, 1, 1, 0, 0])
        s = response({}, 8, log([2.5, 1.25, 1.5, 0.5, 0.5]), ref)
        self.assertEqual(
            (s["gap_shift"], s["margin"], s["smaller"], s["best_changed"]), (0.25, 1, 1, 0)
        )

    def test_position(self):
        from benchmarks.resource178 import position_error

        dst = (1, 1, 4)
        for pos, why in [
            ([1, 1, 5], "time_only"),
            ([0, 1, 4], "spatial"),
            ([0, 1, 5], "both"),
            (None, "no_position"),
        ]:
            self.assertEqual(position_error([(pos, 0, 1.0)], dst), why)

    def test_mass(self):
        g = SimpleNamespace(n=2, groups=[[1], []], audit_level=1)
        w = layer(
            g,
            dict(
                paths=[(0,), (1,)],
                events={("unknown", (2,)): 0.1, UNKNOWN: 0.2, FAIL: 0.3, REPEAT: 0.15},
            ),
        )
        self.assertEqual((w["outside"], w["unknown"], w["added"]), (0.1, 0.2, 1))
        self.assertAlmostEqual(w["tail"], 0.25)

    def test_bounds(self):
        p = [[1, 0, 0], [1, 1, 0], [1, 1, 1]]
        rows = [
            layer(
                SimpleNamespace(n=1, groups=[[1]], audit_level=i),
                dict(paths=[(0,)], events={FAIL: 1}),
            )
            for i in range(4)
        ]
        verify_layers([rows] * 3, [p] * 3, "E48")
        rows[-1]["added"] = 65
        with self.assertRaises(AssertionError):
            verify_layers([rows] * 3, [p] * 3, "E48")
        rows[-1]["added"] = 0
        rows[0].update(depth=13, visited=13, nodes=13)
        with self.assertRaises(AssertionError):
            verify_layers([rows] * 3, [p] * 3, "E48")

    def test_fixed_five(self):
        rows = [
            dict(cmd=c, fail=0, closed=0, u=1, depth=2, q=0, A=0) for c in (0, -2, 2, -1, 1, 0)
        ]
        rows[-1].update(u=0, closed=1)
        v = metrics(dict(rows=rows, missing=[0] * 6, j=5, base=12), [0.1], [1, 1, 0, 0, 0])
        self.assertEqual((v["u"], v["u5"], v["hit"]), (0, 1, 1))

    def test_holm(self):
        rows = [dict(p=p) for p in (0.03, 0.01, 0.012, 0.8)]
        holm(rows)
        self.assertEqual([x["holm"] for x in rows], [0.06, 0.04, 0.04, 0.8])

    def test_replay(self):
        r = dict(logs=[dict(cpu=1, wall=2, j=3)], rss_kib=1, arm="C24")
        self.assertEqual(strip(r), dict(logs=[dict(j=3)], arm="C24"))
        self.assertIn("cpu", r["logs"][0])
