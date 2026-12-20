"""只检查 R159 诊断，不改变原规划器。"""

import unittest

import numpy as np

from benchmarks.direction_audit import label_check, measures, stability
from benchmarks.direction_fit import METHODS, REPEATS, balanced, labels
from experiments.direction_trials import TEST, seeds
from experiments.input_trials import CASES
from experiments.ranking import TASKS


class DirectionAuditTest(unittest.TestCase):
    def test_tape_names(self):
        tapes = [z for t in TASKS for c in (*CASES, *TEST) for z in seeds(t, c)]
        self.assertEqual(len(set(tapes)), 144)

    def test_balanced_pairs(self):
        for n in (42, 48):
            x = balanced(n, 15901)
            self.assertTrue(all(len(set(row.ravel())) == 6 for row in x))
            self.assertEqual(np.ptp(np.bincount(x[:, 0].ravel())), 1)
            self.assertEqual(np.ptp(np.bincount(x.ravel())), 1)

    def test_same_sample_budget(self):
        q = np.tile(np.arange(10, dtype=float), (3, 1))
        rows = [dict(q=q, shortlist=[9, 2, 4, 0, 1]) for _ in range(48)]
        sign, weight, stats = labels(rows)
        self.assertEqual(len(stats), len(METHODS) * REPEATS)
        for k, r in enumerate(stats):
            if r["mode"] == "even3":
                self.assertEqual((r["cost"], r["exposed"], r["pairs"]), (6, 10, 48))
                self.assertTrue(np.array_equal(sign[k], sign[k - 2]))
                self.assertTrue(np.array_equal(weight[k], weight[k - 2]))
            if r["mode"] == "wide1":
                self.assertEqual((r["cost"], r["pairs"]), (6, 144))
            if r["mode"].startswith("top"):
                self.assertEqual(r["exposed"], 2)
        self.assertLess(float(weight.sum(-1).max()), 1)

    def test_changed_signs_and_ties(self):
        q = np.arange(10.0)
        r = dict(task="a", case=1, q=np.stack([q, -q, -q]))
        self.assertEqual(stability(r)["flip"], 45)
        r["q"][:] = 0
        self.assertEqual(stability(r)["common"], 0)
        self.assertEqual(label_check(r)["double_loss"], 0)
        self.assertEqual(label_check(r)["single_hit"], 1)

    def test_no_tiebreak_using_outcome(self):
        q = np.zeros((3, 10))
        q[0, 0] = 1
        check = label_check(dict(task="a", case=1, q=q))
        self.assertAlmostEqual(check["double_loss"], 0.9 / 3)
        self.assertAlmostEqual(check["single_loss"], 0.9 / 3)

    def test_tree_precedence(self):
        q = np.tile(np.arange(10.0), (2, 1))
        r = dict(
            q=q, success=(q > 0).astype(float), scores=[1] + [0] * 9, prior=np.ones(10) / 10
        )
        change = np.zeros((2, 1, 10))
        change[0, 0, -1] = 2
        a = measures([r], change, False)
        b = measures([r], change, True)
        np.testing.assert_array_equal(a["first"].ravel(), [9, 0])
        np.testing.assert_array_equal(b["first"].ravel(), [0, 0])
        np.testing.assert_array_equal(b["miss"].ravel(), [0, 5])
        np.testing.assert_array_equal(b["safe"].ravel(), [0, 0])


if __name__ == "__main__":
    unittest.main()
