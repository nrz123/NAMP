"""加深搜索后，整回合断点必须和不中断的训练得到相同结果。"""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if find_spec("mujoco"):
    from experiments import deeper
    from namp.training import _digest, _save


@unittest.skipUnless(find_spec("mujoco"), "requires navigation extra")
class DeeperTest(unittest.TestCase):
    def test_resume_only_committed_episodes(self):
        def simulate(case, state, config, folder, peak):
            updated = dict(c=state["c"] + 2, tree=state["tree"] + 1)
            info = dict(
                loaded=True,
                before=dict(state_sha256=_digest(state)),
                after=dict(state_sha256=_digest(updated)),
            )
            return dict(case=case, steps=1, outcome="gate", training=info), updated

        with TemporaryDirectory() as tmp, patch.object(deeper, "frozen"):
            origin = Path(tmp)
            out = origin / "batch"
            state = dict(c=7, tree=5)
            _save(origin / "base.json.gz", state)
            first = simulate(1, state, None, out, 0.0)
            with patch.object(deeper, "train_case", side_effect=[first, InterruptedError]):
                with self.assertRaises(InterruptedError):
                    deeper.run(out, origin, 1, 2)
            with self.assertRaisesRegex(ValueError, "resume requires"):
                deeper.run(out, origin, 1, 2, replace(deeper.DEEP, depth=8))
            # 更改锚点定义也必须开启新批次，不能把两种评分混到同一个断点中。
            with self.assertRaisesRegex(ValueError, "resume requires"):
                deeper.run(out, origin, 1, 2, gate_anchor_peak=0.3)
            with patch.object(deeper, "train_case", side_effect=simulate) as train:
                deeper.run(out, origin, 1, 2)
                deeper.run(out, origin, 1, 2)
                train.assert_called_once_with(2, first[1], deeper.DEEP, out, 0.0)
            self.assertEqual(deeper.read(origin / "base.json.gz"), state)
            self.assertEqual(deeper.read(out / "base.json.gz"), dict(c=11, tree=7))
            rows = deeper.read(out / "base_episodes.json.gz")
            self.assertEqual([r["case"] for r in rows], [1, 2])

    def test_protect_source_and_holdout(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "differ"):
                deeper.run(root, root)
            with self.assertRaisesRegex(ValueError, "overlap"):
                deeper.run(root / "batch", root, deeper.HOLDOUT.start - 1, 2)
