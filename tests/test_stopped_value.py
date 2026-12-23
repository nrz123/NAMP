"""Value of entering a stopped cell, including the last unexpanded layer."""

import unittest
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np

from experiments import flight214
from namp import AnchorRegion, Config, RegionPlanner, RiskConfig, policy, uncertainty
from namp.coordinates import FineFrame
from namp.diffusion import diffuse
from namp.graph import DEAD, GOAL, Model, Row, discounted_coefficients
from namp.mapped import MappedField
from namp.regional import RegionalMemory
from namp.regression import coarse_to_fine
from namp.replay import ReusingModel
from namp.signed import Signed
from scenarios.flight203 import Flight

STEP = ("delta", (1,))


def row(label, duration=1, mass=1.0, other=DEAD):
    law = {(label, duration): mass}
    if mass < 1:
        law[other, 1] = 1 - mass
    return Row((0,), law, discounted_coefficients(law, 0.9), 0.0, {}, set(), law)


def chain(rows, *, cfg=RiskConfig(), anchors=(), mapped=False, signed=False, level=0):
    memory = RegionalMemory(anchors)
    if mapped:
        memory.field_type = MappedField
        memory.indexed = True
    field = memory.bind(SimpleNamespace(frame=FineFrame((1.0,), (0.0,)), env=None))
    if signed:
        field.signed = Signed("scalar")
    p = SimpleNamespace(
        c=cfg,
        memory=memory,
        regions=field,
        branch_anchors=set(),
        visits=defaultdict(Counter),
        chain_cache={},
        metrics=Counter(),
        layer_decay=0.9,
        filter_self_loops=True,
        stopped_value=-1.0,
    )
    model = ReusingModel if mapped else Model
    g = model([[] for _ in rows], rows, (level,), [(i,) for i in range(len(rows))])
    g.stats = p.metrics
    memory.attach(p, g)
    policy.bind_bonus(p, g)
    return p, g


class StoppedValueTests(unittest.TestCase):
    def test_only_stopped_successor_backs_up_through_two_edges(self):
        for cfg in (Config(), RiskConfig()):
            for level in (0, 1):
                p, g = chain(
                    [[row(STEP)], [row(STEP)], [row(DEAD), row(DEAD)]], cfg=cfg, level=level
                )
                coarse_to_fine(p, [g])
                self.assertEqual(g._dead, [False, False, True])
                np.testing.assert_allclose(g.values(), [-0.81, -0.9, -1])
                self.assertEqual(g.store[(2,)], -1)
                self.assertEqual(diffuse(p, g)["events"][DEAD], 1)
                self.assertFalse(p.branch_anchors)

    def test_depth_limit_uses_known_boundary_before_any_write(self):
        for mapped in (True, False):
            p, g = chain(
                [[row(STEP)], [row(DEAD)]], cfg=RiskConfig(depth=1), mapped=mapped, signed=True
            )
            self.assertEqual(g.scores(0)[0], -0.9)
            self.assertEqual(uncertainty.variance(g, 0, 0, p.c, 0.9), 0.0)
            self.assertEqual(policy.root_missing(g), [0.0])
            self.assertEqual(p.regions.revision, 0)
            coarse_to_fine(p, [g])
            self.assertEqual(diffuse(p, g)["paths"], [(0,)])
            self.assertAlmostEqual(g.read(0), -0.9)
            self.assertEqual(p.regions.signed.records[1], (0.0, 0.9, 0.0, 0.0))

    def test_previous_value_and_variance_cannot_dilute_stopped_cell(self):
        for signed in (True, False):
            p, g = chain([[row(STEP)], [row(DEAD)]], mapped=True, signed=signed)
            g.store.update_region((1,), 0.8, 0.0, 0.25)
            if signed:
                p.regions.signed.records[1] = (0.8, 0.0, 0.0, 0.0)
            self.assertEqual(g.values()[1], -1)
            coarse_to_fine(p, [g])
            self.assertEqual(g.store[(1,)], -1)
            self.assertEqual(g.variance[(1,)], 0)
            if signed:
                self.assertEqual(p.regions.signed.records[2], (0, 1, 0, 0))

    def test_duration_probability_and_escape_are_not_collapsed(self):
        p, g = chain([[row(STEP), row(STEP, 2, 0.25, GOAL), row(DEAD)], [row(DEAD)]])
        np.testing.assert_allclose(g.scores(0), [-0.9, 0.75 * 0.9 - 0.25 * 0.9**2, 0])
        self.assertEqual(uncertainty.backup(g, 0, p.c, 0.9), 1)
        self.assertAlmostEqual(g.read(0), 0.4725)
        self.assertFalse(g.dead(0))
        _, g = chain([[row(STEP, 1, 0.25)], [row(DEAD)]])
        self.assertAlmostEqual(g.scores(0)[0], -0.225)

    def test_anchors_and_unmodeled_points(self):
        for fixed in (1.0, -1.0):
            p, g = chain(
                [[row(STEP)], [row(DEAD)]],
                anchors=[AnchorRegion((0.5,), (1.5,), fixed)],
                signed=True,
            )
            coarse_to_fine(p, [g])
            self.assertEqual(g.read(1), fixed)
            self.assertAlmostEqual(g.read(0), 0.9 * fixed)
        _, g = chain([[row(STEP)]])
        self.assertEqual(g.scores(0)[0], 0.0)
        self.assertEqual(policy.root_missing(g), [1.0])

    def test_current_default_and_historical_arms(self):
        p = RegionPlanner(Flight(214201, "near"), flight214.config("r214"))
        self.assertEqual(p.stopped_value, -1.0)
        self.assertTrue(p.filter_self_loops and p.rerank_blend)
        old = RegionPlanner(Flight(214201, "near"), p.c, replay_r214=True)
        self.assertIsNone(old.stopped_value)
        self.assertTrue(old.filter_self_loops)
        for arm in flight214.ARMS:
            self.assertIsNone(flight214.make(214201, "near", arm).stopped_value)
