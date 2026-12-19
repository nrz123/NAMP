"""核心不依赖任何任务。集成测试从只读的现有学习器恢复。"""

import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from namp import Config, Environment, run_episode
from namp.abstraction import drop_self_loops
from namp.attention import SparseChain
from namp.episode import trajectory_return
from namp.graph import DEAD, GOAL, discounted_coefficients
from namp.planner import Planner
from namp.training import training_session
from scenarios.run import GROUPS, ROOT, STREAMS, run
from scenarios.tanks import Dual, PeakTank


class Still(Environment):
    actions = [[0.0], [1.0], [-1.0]]
    limit = 3

    def initial(self, rng):
        return [0.0]

    def transition(self, state, action):
        return state

    def score(self, state):
        return 0.0

    def event(self, state):
        return 0


class CoreTest(unittest.TestCase):
    def test_self_loop_removal_preserves_other_mass(self):
        same = ("delta", (0,))
        final = ("delta", (0,), GOAL)
        move = ("delta", (1,))
        law = drop_self_loops({(same, 1): 0.6, (move, 1): 0.3, (final, 1): 0.1})
        self.assertEqual(law, {(DEAD, 1): 0.6, (move, 1): 0.3, (final, 1): 0.1})
        weights = discounted_coefficients(law, 0.8)
        self.assertEqual(weights[DEAD], 0.0)
        self.assertAlmostEqual(weights[move], 0.24)
        self.assertEqual(drop_self_loops({(same, 1): 1.0}), {(DEAD, 1): 1.0})

    def test_sparse_probability_input(self):
        graph = type("Graph", (), {"points": [(4, 4), (5, 4), (8, 4)]})
        chain = {"root": 0, "arrivals": {0: 1.0, 1: 0.25, 2: 0.5}}
        x = SparseChain.from_chain(graph, chain, 3)
        self.assertEqual(x[1, 1], 1.0)
        self.assertEqual(x[2, 1], 0.25)
        self.assertEqual(x[0, 0], 0.0)
        self.assertEqual(x.matrix.shape, (2, 3))

    def test_config(self):
        for kwargs in (
            dict(window=1),
            dict(c_window=4),
            dict(layer_decay=1.1),
            dict(samples=9),
            dict(value_iterations=1),
        ):
            with self.assertRaises(ValueError):
                Config(**kwargs)

    def test_return(self):
        self.assertAlmostEqual(trajectory_return([0, 0.4, 0.6], 0, 0.5), 0.4)
        self.assertAlmostEqual(trajectory_return([0, 0.4, -1], -1, 0.5), -0.65)

    def test_same_chain_is_legal_and_decision_is_single_use(self):
        # 独立合成环境只检查建链，不训练或写入存档。
        env = Still(1)
        p = Planner(env, Config(max_scales=1))
        decision = p.plan()
        self.assertEqual(env.steps, 0)
        self.assertEqual([x["nodes"] for x in decision.passes], [[1]] * 3)
        self.assertEqual([x["after"] for x in decision.passes], [0.0] * 3)
        p.execute(decision)
        with self.assertRaises(RuntimeError):
            p.execute(decision)
        self.assertEqual(env.steps, 1)


class ResumeTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source = next((ROOT / "checkpoints/low").glob("main_*.gz"))

    def test_missing_or_incompatible_checkpoint(self):
        dest = self.work / "model.gz"
        with self.assertRaises(FileNotFoundError):
            run_episode(Dual(433000), dest)
        with self.assertRaises(ValueError):
            run_episode(PeakTank(133000), dest, source=self.source)
        self.assertFalse(dest.exists())

    def test_all_archived_learners(self):
        for group, (task, case) in GROUPS.items():
            for series, seed in STREAMS.items():
                (source,) = (ROOT / "history/R129" / group).glob(f"{series}_*.gz")
                expected = ROOT / "benchmarks/reference" / group / f"{series}.expected.gz"
                with gzip.open(expected) as file:
                    digest = json.load(file)[-1]["training"][-1]
                p = Planner(task(case), Config(seed=seed))
                with training_session(p, self.work / "state.gz", source=source) as (info, _):
                    self.assertTrue(info["loaded"])
                    self.assertEqual(info["before"]["state_sha256"], digest)
                    self.assertGreater(info["before"]["visits"], 0)
                    self.assertGreater(info["before"]["c_updates"], 0)

    def test_resume_twice(self):
        baseline = self.source.read_bytes()
        first = run("low", "main", 433000, self.work)
        second = run("low", "main", 433001, self.work)
        self.assertEqual(self.source.read_bytes(), baseline)
        self.assertEqual(first["training"]["after"], second["training"]["before"])

    def test_window_feedback(self):
        env = Dual(233000)
        env.limit = 5
        source = next((ROOT / "checkpoints/regular").glob("main_*.gz"))
        from namp.search import settle

        callbacks = []

        def record(p, pending, reward):
            callbacks.append((env.steps, len(pending), len(p.C.updates)))
            settle(p, pending, reward)

        with patch("namp.episode.settle", record):
            result = run_episode(
                env, self.work / "state.gz", Config(paired_feedback=False), source=source
            )
        self.assertEqual(env.fractional_queries, 0)
        self.assertEqual(result["metrics"]["direction_searches"], env.steps)
        self.assertEqual(result["metrics"]["complete_iterations"], 3 * env.steps)
        self.assertEqual(callbacks[0][0], min(4, env.steps))
        self.assertEqual(callbacks[0][2], 0)
        self.assertEqual(len(callbacks), len(result["windows"]))
        before, after = (result["training"][key] for key in ("before", "after"))
        self.assertAlmostEqual(after["visits"] - before["visits"], sum(x[1] for x in callbacks))
        for window in result["windows"]:
            for d in window["steps"]:
                a, b, c = d["passes"]
                self.assertEqual([a["search"], b["search"], c["search"]], [True, False, False])
                self.assertEqual(a["path"], b["path"])
                self.assertEqual(a["path"], c["path"])
                self.assertEqual(b["priors"] + c["priors"], 0)
                np.testing.assert_array_equal(
                    [a["after"], b["after"]], [b["before"], c["before"]]
                )
