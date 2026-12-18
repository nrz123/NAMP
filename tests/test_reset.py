"""检查实验起点、中间存档和默认续训来源。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.train import read_state
from namp import Config
from namp.planner import Planner
from namp.training import training_session
from scenarios.run import GROUPS, ROOT, STREAMS


class ResetTest(unittest.TestCase):
    def test_only_tree_cleared(self):
        for g in GROUPS:
            for s in STREAMS:
                (old,) = (ROOT / "history/R129" / g).glob(f"{s}_*.gz")
                state = read_state(old)
                start = read_state(ROOT / "results/start" / g / f"{s}.json.gz")
                self.assertTrue(state["tree"])
                self.assertEqual(start, {**state, "tree": []})

    def test_all_new_snapshots_resume(self):
        info = json.loads((ROOT / "results/states.json").read_bytes())["reset"]
        self.assertEqual(len(info), 9)
        with TemporaryDirectory() as work:
            for lane in info:
                g, s = lane["group"], lane["series"]
                (source,) = (ROOT / "checkpoints" / g).glob(f"{s}_*.gz")
                task, base = GROUPS[g]
                p = Planner(task(base), Config(seed=STREAMS[s]))
                with training_session(p, Path(work) / "test.gz", source=source) as (data, _):
                    self.assertTrue(data["loaded"])
                    self.assertEqual(data["before"], lane["after"])
                    self.assertGreater(data["before"]["visits"], 0)
                    self.assertGreater(data["before"]["c_updates"], lane["before"]["c_updates"])
