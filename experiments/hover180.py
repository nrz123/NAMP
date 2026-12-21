"""独立新任务的完整 NAMP 训练与冻结预算对比。"""

from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path

from experiments.diverse import read
from experiments.reliable import CFG as ORIGINAL
from namp import run_episode
from namp.planner import Planner
from namp.training import _digest, _identity, _save, _snapshot
from scenarios.hover180 import Hover

CFG = replace(ORIGINAL, root_extra_iterations=1, probes=2, comparisons=2)
FINE = replace(CFG, max_scales=1)
CAP = 4000
ARCHIVE = Path(__file__).resolve().parents[1] / "portability180"
TRAIN = {"a": range(180011, 180015), "b": range(180031, 180035)}
TEST = range(180101, 180133)


def snapshot(g):
    return ARCHIVE / g / "learned.json.gz"


def train(g):
    folder = snapshot(g).parent
    folder.mkdir(exist_ok=True)
    seed = folder / "initial.json.gz"
    log = folder / "train.json.gz"
    if log.exists():
        return
    if seed.exists() or snapshot(g).exists():
        raise RuntimeError("use a fresh training folder")
    p = Planner(Hover(TRAIN[g].start), CFG)
    _save(seed, _snapshot(p, _identity(p), 0))
    data = []
    for c in TRAIN[g]:
        row = run_episode(Hover(c), snapshot(g), CFG, source=seed)
        assert row["training"]["loaded"]
        data.append(row)
        w = row["windows"][0]
        print(g, c, row["steps"], len(w["pairs"]), len(w["updates"]), flush=True)
    _save(
        log,
        dict(
            config=asdict(CFG),
            episodes=data,
            start=_digest(read(seed)),
            end=_digest(read(snapshot(g))),
        ),
    )


if __name__ == "__main__":
    with get_context("fork").Pool(2) as pool:
        pool.map(train, TRAIN)
