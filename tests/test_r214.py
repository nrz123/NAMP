"""Regression cases for stopped rows, terminal labels, and post-blend competition."""

import unittest
from types import SimpleNamespace

import numpy as np

from experiments import flight213, flight214
from namp import ActionBlend, RegionField, RiskConfig
from namp.coordinates import FineFrame
from namp.graph import DEAD, FAIL, GOAL, Model, Row, discounted_coefficients
from namp.signed import Signed
from namp.uncertainty import backup
from namp.weighted import final_control, representative_scores


def row(a, lab, mass=1.0):
    law = {(lab, 1): mass}
    if mass < 1:
        law[DEAD, 1] = 1 - mass
    return Row((float(a),), law, discounted_coefficients(law, 0.97), 0.0, {}, set(), law)


def graph(rows, signed=False):
    g = Model([[0]], [rows], (0,), [(0,)])
    g.filter_self_loops = True
    f = RegionField(FineFrame((1.0,), (0.0,)))
    if signed:
        f.signed = Signed("scalar")
    g.regions = g.store = f.view((0,))
    g.variance = g.regions.variances
    return g


def choose(reps, q, proposal=None, fail=()):
    rows = reps + ([] if proposal is None else [proposal])
    g = graph(rows)
    p = SimpleNamespace(
        plan_root=0,
        actions=[r.action for r in reps],
        filter_self_loops=True,
        rerank_blend=True,
        action_blend=ActionBlend(),
        root_predictions={r.action: i for i, r in enumerate(rows)},
        boundary=SimpleNamespace(event=lambda i: -int(i in fail), point=lambda i: (i,)),
        increment=SimpleNamespace(row=lambda *args: proposal),
    )
    _, _, _, j, report = final_control(p, g, np.array(q, float), None)
    return j, report


class RuleTests(unittest.TestCase):
    def test_partial_and_terminal_rows_survive(self):
        rows = [row(0, DEAD), row(-1, ("delta", (0,), FAIL)), row(1, FAIL, 0.25)]
        g = graph(rows)
        self.assertFalse(g.dead(0))
        self.assertEqual(list(g.plan_select()), [2])
        self.assertEqual(g.best_action(0, g.values()), (2, -0.97 * 0.25))
        self.assertEqual(backup(g, 0, RiskConfig(), 0.97), 2)
        self.assertAlmostEqual(g.read(0), -0.97 * 0.25)
        self.assertFalse(row(0, ("delta", (0,), GOAL)).stopped)

    def test_stopped_cell_overwrites_history_in_both_channels(self):
        for signed in (False, True):
            g = graph([row(0, DEAD), row(1, DEAD)], signed)
            g.store.update_region((0,), 0.75, 0.0, 0.15)
            if signed:
                g.store.field.signed.records[1] = (0.75, 0.0, 0.0, 0.0)
            backup(g, 0, RiskConfig(), 0.97)
            self.assertEqual(g.read(0), 0.0)
            self.assertEqual(g.variance[(0,)], 0.0)
            if signed:
                self.assertEqual(g.store.field.signed.records[2], (0.0,) * 4)

    def test_stopped_rows_do_not_enter_weights_or_reappear_after_averaging(self):
        reps = [row(0, DEAD), row(-1, GOAL), row(1, GOAL)]
        p = SimpleNamespace(
            filter_self_loops=True,
            boundary=None,
            fine_exp=(0,),
            regions=graph(reps).store.field,
        )
        self.assertEqual(representative_scores(p, 0, reps).tolist(), [-np.inf, 0.97, 0.97])
        j, report = choose(reps, [0, -0.4, -0.4])
        self.assertEqual((j, report["contributors"], report["rejected"]), (1, 2, True))

    def test_new_blend_must_win_its_own_score(self):
        reps = [row(-1, GOAL), row(1, GOAL)]
        for q, choice in [(-0.9, 0), (-0.3, 0), (-0.1, 2)]:
            j, _ = choose(reps, [-0.3, -0.3, q], row(0, GOAL))
            self.assertEqual(j, choice)
        j, report = choose(reps, [-0.3, -0.3, 0], row(0, DEAD))
        self.assertEqual((j, report["rejected"]), (0, True))

    def test_no_live_controls_is_separate_from_all_live_controls_failing(self):
        j, report = choose([row(1, DEAD), row(0, DEAD)], [0, 0])
        self.assertEqual((j, report["contributors"], report["all_stopped"]), (1, 0, True))
        j, report = choose([row(0, DEAD), row(1, FAIL)], [0, -0.97], fail=(1,))
        self.assertEqual((j, report["no_safe_move"]), (1, True))

    def test_paired_protocol_and_old_replay(self):
        seed = flight214.TEST.start
        self.assertFalse(set(flight213.TEST) & set(flight214.TEST))
        self.assertEqual(flight214.config("control"), flight214.config("r214"))
        self.assertEqual(flight213.config("centered"), flight214.config("r214"))
        for arm in flight214.ARMS:
            p = flight214.make(seed, "cross", arm, flight214.Frozen)
            self.assertEqual(p.filter_self_loops, arm == "r214")
            self.assertEqual(p.rerank_blend, arm == "r214")
            self.assertTrue(p.center_on_state and p.limit_by_span)
            self.assertFalse(p.c.use_b or p.explore)
