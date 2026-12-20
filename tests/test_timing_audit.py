"""检查 R160 的时间坐标、结算和统计单位，不依赖最终成绩。"""

import unittest

from benchmarks.timing_audit import confidence, horizon_check, matched, pair_metrics, transfer
from benchmarks.timing_data import compare_paths, replay, weight
from experiments.diverse import read
from experiments.ranking import CFG, TASKS
from experiments.timing_trials import ARCHIVE, seeds, slots, specs, times


class TimingTest(unittest.TestCase):
    def test_positions(self):
        self.assertEqual(
            list(slots([2, 3, 1, 2, 3])),
            [(1, 1, 0), (2, 1, 2), (2, 2, 3), (2, 3, 4), (3, 1, 5), (5, 1, 8)],
        )
        self.assertEqual(len(list(slots([3] * 3))), 5)
        self.assertEqual(list(slots([3, 0, 1])), [(1, 1, 0), (3, 1, 3)])

    def test_times(self):
        draws = [z for x in specs() for z in seeds(*x)]
        self.assertEqual(len(set(draws)), len(draws))
        for t, (make, _) in TASKS.items():
            a, b, c = times(t)
            self.assertTrue(0 < a < b < c <= make.limit - 8)

    def test_delayed_failure(self):
        a = dict(actions=[[0]] * 8, rewards=[0.0] * 8)
        b = dict(actions=[[0], [1]], rewards=[0.0, -1.0])
        m = compare_paths(a, b, 8, 0.97)
        self.assertEqual(m["first"], 2)
        self.assertAlmostEqual(m["gap"], 0.97**2)
        self.assertEqual(m["safe"] - m["other_safe"], 1)
        r = pair_metrics([m, compare_paths(b, a, 8, 0.97)])
        self.assertEqual((r["absolute"], r["impact"]), (m["gap"], 0.0))
        self.assertEqual((r["label"], r["delay"], r["changed"]), ("flip", "later", 1))
        self.assertEqual(r["safe_delta"], 0)

    def test_horizon_agreement(self):
        delayed = dict(gap=0.01, d4=0.0, d8=-0.003, full=0.1, first=5)
        rows = list(horizon_check([("middle", delayed)]))
        self.assertEqual(rows[0]["missed"], 1)
        self.assertEqual(rows[1]["flipped"], 1)
        self.assertEqual(rows[2]["lag5_8"], 1)
        self.assertEqual(rows[-1]["n"], 0)

    def test_repeat_threshold(self):
        self.assertEqual(confidence(0.01, 0.001, 0.001), "weak")
        self.assertEqual(confidence(-0.01, -0.02, 0.001), "same")
        self.assertEqual(weight(CFG.rank_min, 2), 0)
        self.assertAlmostEqual(weight(CFG.rank_scale, 1), 0.125)
        r = list(transfer([dict(gap_a=0.02, gap_b=-0.0002, entries=3)]))
        self.assertEqual([x["n"] for x in r], [2, 1, 1])
        self.assertEqual(r[-1]["reversed"], 1)
        self.assertEqual(r[-1]["loss"], 0.0002)

    def test_common_prefix_only(self):
        items = []
        for phase in ("early", "middle", "late"):
            for c in (1, 2, 3):
                if c == 3 and phase == "late":
                    continue
                items.append(
                    dict(
                        task="a",
                        case=c,
                        phase=phase,
                        state=(phase, c),
                        slot="I2L1",
                        impact=c,
                        h8=c,
                        signed=c,
                        safe_delta=0,
                        label="same",
                    )
                )
        rows = list(matched(items))
        self.assertTrue(rows)
        self.assertTrue(all(x["n"] == 2 and x["delta"] == 0 for x in rows))

    def test_reject_modified_tape(self):
        row = next(r for r in read(ARCHIVE / "trials.json.gz") if r.get("pairs"))
        replay(row)
        row["pairs"][0]["paths"][0]["seed"] += 1
        with self.assertRaises(AssertionError):
            replay(row)


if __name__ == "__main__":
    unittest.main()
