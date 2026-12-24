"""R223 experimental controls and training-slot isolation."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from experiments.flight223 import ARMS, TEST, make, study
from experiments.flight223_continue import extension
from experiments.flight_training import CAP, LIMIT, Frozen
from experiments.hover181 import stream
from namp import trajectory
from namp.training import _identity


class R223(TestCase):
    def test_shared_budgets_and_environment(self):
        a, b = [make(TEST.start, "middle", arm, Frozen) for arm in ARMS]
        self.assertEqual(a.c, b.c)
        self.assertEqual((CAP, LIMIT, a.c.budget_cap, a.c.depth), (4000, 1.5, 20, 12))
        self.assertEqual(_identity(a), _identity(b))
        self.assertEqual(a.soft_policy, b.soft_policy)
        self.assertEqual([a.C.embed.in_features, b.C.embed.in_features], [13, 15])
        self.assertTrue(a.boundary.exact_nodes and b.boundary.exact_nodes)
        np.testing.assert_array_equal(a.boundary.env.wind, b.boundary.env.wind)
        self.assertIsNot(a.tree, b.tree)

    def test_fresh_schedule(self):
        ids = set(TEST)
        for group in "ab":
            for phase in [study, extension]:
                case_ids = [s for s, _ in phase.tasks(group)]
                self.assertTrue(all(stream(s) == group for s in case_ids))
                self.assertFalse(ids.intersection(case_ids))
                ids.update(case_ids)

    def test_first_comparable_keeps_one_slot_per_segment(self):
        def collect(first, aux=False, win=False):
            e = SimpleNamespace(
                steps=0,
                limit=8,
                s=np.zeros(12),
                gamma=0.97,
                waypoint_reward=lambda s: 0,
                event=lambda s: int(win and e.steps == 8),
            )
            node = Mock(visits=np.array([1.0, 3.0]))
            other = SimpleNamespace(direction=np.array([1]), target=np.array([0, 1]))
            credit = SimpleNamespace(
                reference=1,
                heads=[1, 2],
                matrix=Mock(),
                direction=np.array([2]),
                target=np.array([1, 0]),
                node=node,
                alternative=lambda: other,
            )

            def plan():
                return SimpleNamespace(
                    step=e.steps,
                    action=[0],
                    passes=[],
                    credits=[credit] if e.steps in (1, 2, 4, 6) else [],
                )

            p = SimpleNamespace(
                boundary=SimpleNamespace(env=e),
                branch=0,
                c=SimpleNamespace(probes=2, window=4, rank_min=0.0),
                C=SimpleNamespace(updates=[], rank_pair=Mock(), update=Mock()),
                success_visits=aux,
                metrics=Counter(),
                plan=plan,
                execute=lambda d: setattr(e, "steps", e.steps + 1),
            )
            if first:
                p.first_comparable = True
            with (
                patch.object(trajectory, "fork", return_value=None),
                patch.object(trajectory, "simulate", return_value=dict(rewards=[0], calls=1)),
            ):
                result = trajectory.collect(p)
            self.assertEqual(node.update.call_count, 2 * len(result["pairs"]))
            self.assertEqual(p.C.update.call_count, len(result["pairs"]) if aux and win else 0)
            for call in p.C.update.call_args_list:
                np.testing.assert_allclose(call.args[1], [0.25, 0.75])
                self.assertEqual(call.args[2:], (0.1, "success_visits"))
            return [item["step"] for item in result["pairs"]]

        self.assertEqual(collect(False), [4])
        self.assertEqual(collect(True), [1, 4])
        self.assertEqual(collect(True, True), [1, 4])
        self.assertEqual(collect(True, True, True), [1, 4])
        self.assertEqual(collect(True, False, True), [1, 4])
