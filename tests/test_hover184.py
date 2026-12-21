"""R184 switches, diagnostic isolation, prefix semantics and matched schedules."""

import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks.hover180_paths import horizon
from benchmarks.hover184_verify import inspect, realized
from experiments import hover181 as trial
from experiments.hover180 import CFG, Hover
from experiments.hover183 import CASES as PREVIOUS
from experiments.hover184 import ARMS, CASES, MODES, RootOnly, run, settings, specs
from experiments.hover184_trace import regional_pack
from namp import RegionPlanner, fine
from namp.coordinates import FineFrame
from namp.graph import Model, Row, discounted_coefficients


class TestScope(unittest.TestCase):
    def test_six_variants(self):
        self.assertSetEqual(
            set(ARMS), {f"{i}_{f}" for i in ("on", "off") for f in ("all", "root", "none")}
        )
        for a in ARMS:
            cfg, cls = settings(a)
            self.assertEqual(replace(cfg, fit=CFG.fit, interp_budget=CFG.interp_budget), CFG)
            self.assertIs(cls, RootOnly if a.endswith("root") else RegionPlanner)
            self.assertEqual(cfg.fit, not a.endswith("none"))
            self.assertEqual(bool(cfg.interp_budget), a.startswith("on"))
        with self.assertRaises(ValueError):
            settings("other")

    def test_schedule(self):
        jobs = list(specs(Path("."), CASES, MODES))
        self.assertFalse(set(CASES) & set(PREVIOUS))
        self.assertEqual(len(jobs), len(set(jobs)))
        self.assertEqual(len(jobs), len(CASES) * len(MODES) * len(ARMS))
        for mode in MODES:
            for stream in ("a", "b"):
                first = Counter(
                    arm
                    for _, c, arm, m in jobs[:: len(ARMS)]
                    if m == mode and trial.stream(c) == stream
                )
                self.assertEqual(set(first), set(ARMS))
                self.assertLessEqual(max(first.values()) - min(first.values()), 1)

    def test_fit_is_scoped_to_root_and_fixed_proposals_survive(self):
        p = SimpleNamespace(
            actions=[(-1.0,), (1.0,)],
            boundary=SimpleNamespace(point=lambda k: (k,)),
            fine_exp=(0,),
            c=CFG,
            fit_cache={},
            metrics=Counter(),
            fit_root_only=True,
            attach_values=lambda g: g,
        )

        def fake(pp, k, a, fitted=False):
            law = {(("delta", (1,)), 1): 1.0}
            return Row(a, law, discounted_coefficients(law, 0.9), 0.0, {}, {}, law)

        with (
            patch.object(fine, "_cached_row", fake),
            patch.object(fine, "_fit_control", return_value=(0.25,)) as fit,
        ):
            g = fine.model(p, [0, 1, 2], fit_groups={1, 2})
            self.assertEqual(list(map(len, g.rows)), [2, 2, 2])
            fit.assert_not_called()
            g = fine.model(p, [0, 1, 2])
            self.assertEqual(list(map(len, g.rows)), [3, 2, 2])
            self.assertEqual(g.rows[0][-1].action, (0.25,))
            fit.assert_called_once()
            p.root_target = (0.15,)
            g = fine.model(p, [0, 1, 2])
            self.assertEqual(g.rows[0][g.root_choice].action, p.root_target)
            self.assertEqual(list(map(len, g.rows)), [3, 2, 2])
            fit.assert_called_once()

    def test_regional_anchor_stops(self):
        law = {(("delta", (1,)), 1): 1.0}
        row = Row((0.5,), law, discounted_coefficients(law, 0.9), 0.0, {}, {}, law)
        g = Model([[]], [[row]], (0,), [(0,)])
        z = {"selected": [0], "paths": [(0,)]}
        g.regions = SimpleNamespace(anchor=lambda k: -1.0 if k == (1,) else None)
        self.assertEqual(regional_pack(g, z)["rows"][0][2], [[(1,), -1.0, 1.0]])
        g.regions = SimpleNamespace(anchor=lambda k: -1.0)
        self.assertEqual(regional_pack(g, z)["rows"], [])

    def test_prefix_replay_and_replanning(self):
        class Linear:
            s = np.zeros(1)
            steps = 0
            limit = 3
            scales = np.ones(1)

            def transition(self, s, a):
                return np.array(s) + a

            def event(self, s):
                return 0

        frame = FineFrame((1.0,), (0.0,))
        g = dict(
            exp=[0],
            root=0,
            points=[[0], [1]],
            src=[[1.0], [1.0]],
            rows=[[0, 1, [[[1], 0, 1.0]]], [1, 2, [[[2], 0, 1.0]]]],
        )
        e = Linear()
        h = horizon(e, frame, [g], [0.0])
        self.assertEqual((h["raw"], h["strict"], h["executed"]), (2, 2, 0))
        records = [
            dict(action=[1.0], state=[1.0], stop=None),
            dict(action=[-1.0], state=[0.0], stop=None),
        ]
        self.assertEqual(realized(e, frame, [g], records), 1)
        records[0]["state"] = [1.9]
        self.assertEqual(realized(e, frame, [g], records), 0)

    def test_instrumented_root_reuses_checkpoint(self):
        c = CASES.start
        original = trial.Planner
        z = run(c, "off_root", "audit")
        self.assertIs(trial.Planner, original)
        self.assertIsNone(z["stop"])
        self.assertGreater(z["counts"]["solves"], 0)
        self.assertEqual(z["counts"]["other_extra"], 0)
        self.assertEqual(len(Hover(c).actions), 17)
        data = inspect({"iterations": [], "audit": []}, z)
        self.assertEqual(data["covered"] + data["missing"], 0)
        self.assertGreater(len(z["graphs"][0]), 1)
