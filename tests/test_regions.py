"""State-space values, overlap fusion, absorbing boxes and full NAMP integration."""

import unittest
from collections import Counter, defaultdict
from functools import partial
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments import hover181
from experiments.hover180 import CAP, snapshot
from experiments.hover180_run import Meter
from namp import AnchorRegion, Config, RegionField, RegionPlanner, RiskConfig, feedback, policy
from namp.coordinates import FineFrame
from namp.diffusion import diffuse
from namp.graph import DEAD, FAIL, GOAL, Model, Row, discounted_coefficients
from namp.regional import RegionalMemory
from namp.regression import coarse_to_fine
from namp.training import training_session
from namp.uncertainty import mix


class FieldTest(unittest.TestCase):
    def setUp(self):
        self.f = RegionField(FineFrame((1.0,), (0.0,)))
        self.coarse = self.f.view((2,))
        self.fine = self.f.view((0,))

    def test_first_write_uses_visible_value_not_own_history(self):
        # [-2,2) then [.5,1.5). The fine box has no earlier record of its own.
        self.coarse.update_region((0,), 0.8, 0.75, 0.1)
        self.assertAlmostEqual(self.fine.update_region((1,), 0.4, 0.75, 0.2), 0.25)
        self.assertAlmostEqual(self.fine.variances[1,], mix(0.2, 0.1 / 16, -0.2, 0.75))
        self.assertEqual(self.f.read((0.0,)), 0.8)
        self.assertAlmostEqual(self.f.read((0.5,)), 0.25)
        self.assertEqual(self.f.read((1.5,)), 0.8)
        self.assertIsNone(self.f.read((2.0,)))
        self.coarse.update_region((0,), 0.2, 0.5)
        self.assertEqual(self.fine[1,], 0.125)
        self.assertAlmostEqual(self.fine.update_region((1,), 0.1, 0.5), 0.1125)
        self.assertEqual(self.f.revision, 4)

    def test_zero_and_same_center_across_widths(self):
        self.coarse.update_region((0,), 0.0, 0.9)
        self.assertIn((0,), self.fine)
        self.assertEqual(self.fine.update_region((0,), 1.0, 0.75), 0.25)
        self.assertEqual(self.coarse[0,], 0.25)
        self.assertEqual(self.coarse.update_region((0,), 0.75, 0.5), 0.5)
        self.assertEqual(self.fine[0,], 0.125)
        self.assertEqual(self.fine.update_region((7,), 0.8, 1.0), 0.8)
        self.assertEqual(self.coarse.update_region((0,), 0.8, 1.0), 0.5)

    def test_crossed_boxes_keep_nonoverlapping_parts(self):
        f = RegionField(FineFrame((0.5, 2.0), (8.0, -3.0)))
        x, y = f.view((2, 0)), f.view((0, 2))
        self.assertEqual(x.bounds((0, 0)), ((7.0, -4.0), (9.0, -2.0)))
        x.update_region((0, 0), 0.8, 0.5)
        y.update_region((0, 0), -0.4, 0.5)
        self.assertAlmostEqual(f.read((8.0, -3.0)), 0.2)
        self.assertAlmostEqual(f.read((8.0, -6.0)), 0.2)
        self.assertAlmostEqual(f.read((7.0, -3.0)), 0.8)
        self.assertIsNone(f.read((7.0, -6.0)))
        self.assertIsNone(f.read((9.0, -3.0)))

    def test_physical_boundaries_without_epsilon(self):
        f = RegionField(FineFrame((0.1,), (-0.7,)))
        v = f.view((1,))
        for k in range(-4, 5):
            v.update_region((k,), k, 0)
        for k in range(-3, 4):
            lo, hi = v.bounds((k,))
            self.assertEqual(f.read(lo), k)
            self.assertEqual(f.read(hi), k + 1)
            self.assertEqual(f.read(np.nextafter(lo, -np.inf)), k - 1)
            self.assertEqual(f.read(np.nextafter(hi, -np.inf)), k)
            self.assertEqual(f.view((0,))[2 * k - 1,], k / 4)
            self.assertEqual(f.view((0,))[2 * k + 1,], (k + 1) / 4)

    def test_random_history_against_literal_boxes(self):
        f = RegionField(FineFrame((0.5, 0.25), (1.0, -2.0)))
        history = []
        rng = np.random.default_rng(42)

        def literal(x):
            return next(
                (
                    v
                    for a, b, v in reversed(history)
                    if all(left <= q < right for left, q, right in zip(a, x, b))
                ),
                None,
            )

        for _ in range(120):
            view = f.view(tuple(rng.integers(0, 4, 2)))
            k = tuple(rng.integers(-3, 4, 2))
            lo, hi = view.bounds(k)
            center = f.frame.physical(view.center(k))
            old = None
            for a, b, v in reversed(history):
                size = np.subtract(hi, lo)
                src = np.subtract(b, a)
                if all(src >= size) and any(src > size):
                    overlap = np.minimum(b, hi) - np.maximum(a, lo)
                    if all(overlap > 0):
                        old = v * (prod(overlap) / prod(src)) ** 0.5
                        break
                elif all(a <= center) and all(center < b):
                    old = v
                    break
            incoming = rng.uniform(-1, 1)
            expected = incoming if old is None else 0.6 * old + 0.4 * incoming
            self.assertEqual(view.update_region(k, incoming, 0.6), expected)
            history.append((lo, hi, expected))
            for x in [lo, hi, center, rng.uniform(-3, 3, 2)]:
                self.assertEqual(f.read(x), literal(x))

    def test_anchor_priority_even_inside_newer_region(self):
        f = RegionField(self.f.frame, [AnchorRegion((0.5,), (1.5,), 0.65)])
        coarse = f.view((2,))
        self.assertEqual(coarse.update_region((0,), -0.8, 0.9), 0.65)
        self.assertEqual(f.read((0.5,)), 0.65)
        self.assertIsNone(f.read((1.5,)))
        self.assertEqual(f.view((0,)).update_region((1,), -0.9, 0.2), 0.65)
        self.assertEqual(f.revision, 0)
        self.assertEqual(f.view((0,)).variances[1,], 0.0)
        with self.assertRaises(ValueError):
            AnchorRegion((1.0,), (1.0,), 1.0)
        with self.assertRaises(ValueError):
            coarse.update_region((0,), np.nan, 0.5)


def context(cfg=Config(), anchors=()):
    memory = RegionalMemory(anchors)
    field = memory.bind(SimpleNamespace(frame=FineFrame((1.0,), (0.0,)), env=None))
    return SimpleNamespace(
        c=cfg,
        memory=memory,
        regions=field,
        branch_anchors=set(),
        visits=defaultdict(Counter),
        chain_cache={},
        metrics=Counter(),
        layer_decay=0.9,
    )


def graph(p, labels, level=0):
    rows = []
    for label in labels:
        law = {(label, 1): 1.0}
        rows.append([Row((0,), law, discounted_coefficients(law, 0.9), 0.0, {}, {4}, law)])
    g = Model(
        [[] for _ in labels],
        rows,
        (level,),
        [(i,) for i in range(len(labels))],
        source_exp=(0,) if level else None,
    )
    p.memory.attach(p, g)
    policy.bind_bonus(p, g)
    return g


class ChainTest(unittest.TestCase):
    def test_discounted_read_replaces_explicit_parent_injection(self):
        for cfg in [Config(), RiskConfig()]:
            p = context(cfg)
            child = graph(p, [GOAL])
            parent = graph(p, [FAIL], 1)
            parent.lower_selected_rows = (0,)
            with patch("namp.regression._inherit", side_effect=AssertionError):
                coarse_to_fine(p, [child, parent])
            self.assertEqual(p.regions.revision, 2)
            self.assertAlmostEqual(child.read(0), 0.9 * (1 - 1.5 * cfg.value_fusion_p))
            self.assertEqual(parent.read(0), child.read(0))
            self.assertEqual(p.regions.read((0.75,)), -0.9)
            if isinstance(cfg, RiskConfig):
                self.assertEqual(parent.variance[0,], child.variance[0,])

    def test_known_unknown_and_anchor_root(self):
        for labels in [[("delta", (1,))], [("delta", (1,)), DEAD]]:
            p = context(anchors=[AnchorRegion((0.5,), (1.5,), 0.65)])
            g = graph(p, labels)
            chain = diffuse(p, g)
            self.assertEqual(chain["events"], {("anchor", 0.65): 1.0})
            self.assertEqual(chain["paths"], [(0,)])
            self.assertFalse(chain["front"])
            self.assertAlmostEqual(g.scores()[0, 0], 0.9 * 0.65)
            self.assertEqual(g.bonus[0, 0], 0.0)
            self.assertEqual(policy.root_missing(g), [0.0])
        p = context(anchors=[AnchorRegion((-0.5,), (0.5,), -1.0)])
        g = graph(p, [GOAL])
        coarse_to_fine(p, [g])
        self.assertEqual(g.read(0), -1.0)
        self.assertEqual(p.regions.revision, 0)
        self.assertEqual(diffuse(p, g)["events"], {FAIL: 1.0})

    def test_graph_external_successor_updates_are_live(self):
        p = context()
        g = graph(p, [("delta", (1,))])
        self.assertEqual(policy.root_missing(g), [1.0])
        p.regions.view((2,)).update_region((0,), 0.8, 0.9)
        self.assertAlmostEqual(g.scores()[0, 0], 0.18)
        self.assertEqual(policy.root_missing(g), [0.0])
        p.regions.view((0,)).update_region((1,), -0.8, 0.5)
        self.assertAlmostEqual(g.scores()[0, 0], -0.27)
        self.assertEqual(policy.root_missing(g), [0.0])

    def test_hover_reuses_checkpoints_and_isolates_feedback(self):
        for c in (183101, 183102):
            e = Meter(c)
            with patch.object(hover181, "Planner", partial(RegionPlanner, legacy_regions=True)):
                p, _ = hover181.setup(e, "auto")
            with (
                TemporaryDirectory() as tmp,
                training_session(
                    p, Path(tmp) / "tmp.gz", source=snapshot(hover181.stream(c))
                ) as (info, _),
            ):
                p.branch += 1
                self.assertTrue(info["loaded"])
                self.assertGreater(info["before"]["visits"], 0)
                e.ceiling = CAP
                seen = []

                def check(levels, g, phase):
                    self.assertIs(g.store.field, p.regions)
                    self.assertFalse(g.hints)
                    self.assertNotEqual(phase, "inherit")
                    if phase == "begin":
                        seen.append(tuple(g.exp))
                        for k in g.points:
                            x = p.boundary.frame.physical(g.store.center(k))
                            self.assertEqual(p.regions.read(x), g.store.get(k))

                p.observe_backup = check
                d = p.plan()
                self.assertGreater(len(seen), len(d.passes))
                self.assertGreater(p.metrics["graph_patches"], 0)
                self.assertFalse(p.value_cache)
                self.assertGreater(p.regions.revision, 0)
                self.assertEqual(p.regions.read((2.0,) + (0.0,) * 11), -1.0)
                q = feedback.fork(p)
                self.assertIsNot(q.regions, p.regions)
                self.assertIs(q.regions.anchor_at.__self__, q.boundary.env)
                p.execute(d)
                self.assertEqual(e.steps, 1)
