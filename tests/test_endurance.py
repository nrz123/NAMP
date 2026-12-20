"""只用微型存档测试 R162 的边界和独立划分，不在单测中重跑仿真。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.endurance_data import restore, shorten
from experiments.diverse import _save, read
from experiments.endurance import GROUPS, START, TEST, VALID, block, cost, source
from experiments.endurance_eval import PROBES, design, jobs
from namp.training import _digest


class EnduranceTest(unittest.TestCase):
    def test_splits(self):
        groups = [range(i, i + 300) for i in START.values()] + [TEST, VALID, PROBES]
        self.assertEqual(len(set().union(*groups)), sum(map(len, groups)))
        for mode, count in (("valid", 240), ("test", 576), ("probe", 48)):
            self.assertEqual(len(set(jobs(Path("."), mode))), count)
        tapes = set()
        for t in {t for t, _ in GROUPS}:
            slots = set()
            for c in PROBES:
                g, step, i, seeds = design(t, c)
                slots.add((g, step, i))
                self.assertFalse(tapes.intersection(seeds))
                tapes.update(seeds)
            self.assertEqual(len(slots), 8)
        self.assertEqual(len(tapes), 144)

    def test_delta(self):
        old = dict(weights=[1], tree=[[1, 2, 3, [4], [2]], [1, 3, 7, [0], [0]]])
        end = dict(weights=[2], tree=[[1, 2, 3, [8], [3]], old["tree"][1], [7, 7, 2, [0], [0]]])
        fragment = shorten(old, end)
        self.assertEqual(restore(fragment, end), old)
        self.assertEqual(end["tree"][0][3], [8])
        fragment["state"]["weights"] = [3]
        with self.assertRaises(AssertionError):
            restore(fragment, end)

    def test_budget(self):
        self.assertEqual(cost(dict(calls=5, metrics={})), 5)
        for limit in (30, 32):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)

                def save(arm, name, obj):
                    path = source(folder, "buffer", "a", arm).with_name(name + ".json.gz")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    _save(path, obj)

                def log(n, calls):
                    return dict(
                        calls=calls,
                        metrics={"pair_calls": 2},
                        windows=[{"updates": []}],
                        training=dict(loaded=True, after=dict(state_sha256=_digest(n))),
                    )

                def advance(env, path, cfg, source):
                    n = read(source) + 1
                    _save(path, n)
                    return log(n, 8)

                save("reliable", "train", [log(1, limit - 2)])
                save("original", "learner", 1)
                save("original", "train", [log(1, 8)])
                spec = (folder, "buffer", "a", "original", None)
                with patch("experiments.endurance.run_episode", side_effect=advance) as launch:
                    block(spec)
                    block(spec)
                    self.assertEqual(launch.call_count, 2 + int(limit == 32))
                self.assertEqual(read(source(folder, "buffer", "a", "matched")), 3)
                original = source(folder, "buffer", "a", "original")
                self.assertEqual(read(original), 3)
                self.assertEqual(len(read(original.with_name("train.json.gz"))), 3)
                self.assertEqual(original.with_name("overflow.json.gz").exists(), limit == 32)
