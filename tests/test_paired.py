"""实际从 R131 续训一次，确认不改动分支起点。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.train import read_state
from namp.training import _summary
from scenarios.run import ROOT, run


class TestPaired(unittest.TestCase):
    def test_resume_check(self):
        source = ROOT / "paired131/check/models/low/main.json.gz"
        expected = _summary(read_state(source))
        with TemporaryDirectory() as tmp:
            row = run("low", "main", 436000, tmp, arm="check")
            self.assertEqual(row["training"]["before"], expected)
            self.assertEqual(_summary(read_state(source)), expected)
            self.assertGreater(row["metrics"]["verified_decisions"], 0)
            path = Path(tmp) / "check/low/main.json.gz"
            self.assertEqual(_summary(read_state(path)), row["training"]["after"])
