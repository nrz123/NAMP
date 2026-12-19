"""配对干预。只替换第一次真实决策的两级格长增量，第二步起交还 C 与 PUCT。"""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.continuation import HOLDOUT, START, evaluate, read, save
from namp import search

# 两组都取自 R133 末态在留出集的实际选择。下表存累计指数。
PATHS = {
    "uniform": [[1] * 7, [3] * 7],
    "selective": [[0, 2, 2, 2, 2, 2, 2], [0, 2, 3, 2, 2, 2, 2]],
}


def force_first(path):
    original = search.choose_direction

    def choose(planner, graph, chain):
        credit = original(planner, graph, chain)
        if planner.boundary.env.steps == 0:
            target = path[int(any(graph.exp))]
            # 只在冻结评测中替换实际投影方向。评测不使用 credit.target 训练。
            return replace(credit, direction=np.array(target) - graph.exp)
        return credit

    return patch.object(search, "choose_direction", choose)


def probe(folder):
    observed = read(folder / "before.json.gz")
    if [r["case"] for r in observed] != list(HOLDOUT):
        raise ValueError("wrong held-out set")
    swapped = []
    for row in observed:
        chosen = row["steps"][0]["path"]
        if chosen not in PATHS.values():
            raise ValueError("unexpected initial path")
        other = next(path for path in PATHS.values() if path != chosen)
        with force_first(other):
            trial = evaluate(row["case"], START / "base.json.gz")
        assert trial["steps"][0]["path"] == other
        print(row["case"], len(row["steps"]), len(trial["steps"]), trial["outcome"], flush=True)
        swapped.append(trial)
    save(folder / "swapped.json.gz", swapped)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if (args.folder / "swapped.json.gz").exists():
        parser.error("output already exists")
    probe(args.folder)
