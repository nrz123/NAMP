"""R162。按同一训练流续训，在预设回合保存冻结快照，按模型调用量对齐对照。"""

import argparse
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from experiments.diverse import _save, read
from experiments.reliable import ARCHIVE as PRIOR
from experiments.reliable import ARMS, CFG, TASKS, source
from namp import run_episode
from namp.training import _digest

ARCHIVE = PRIOR.parent / "portability162"
START = {"a": 162001, "b": 162301}
ROUNDS = (4, 8, 16, 32)
GROUPS = [
    (t, g)
    for t in ("servo", "pendulum", "drift", "cascade", "thermal", "buffer")
    for g in START
]
VALID = range(162601, 162605)
TEST = range(162701, 162713)
PHASES = ("initial", *(f"r{i}" for i in ROUNDS), "original32", "matched")


def cost(log):
    return log["calls"] + log["metrics"].get("pair_calls", 0)


def initial(t, g):
    return source(PRIOR, t, g, "reliable")


def capture(path, folder, t, g, phase):
    target = source(folder, t, g, phase)
    target.parent.mkdir(parents=True, exist_ok=True)
    copyfile(path, target)


def block(spec):
    """每个训练流串行推进。仅在原方案追平预算时保留超支回合之前的末态。"""
    folder, t, g, arm, n = spec
    path = source(folder, t, g, arm)
    path.parent.mkdir(parents=True, exist_ok=True)
    logs = path.with_name("train.json.gz")
    rows = read(logs) if logs.exists() else []
    if n and len(rows) >= n:
        phase = f"r{n}" if arm == "reliable" else "original32"
        if len(rows) == n and not source(folder, t, g, phase).exists():
            capture(path, folder, t, g, phase)
        assert (
            _digest(read(source(folder, t, g, phase)))
            == rows[n - 1]["training"]["after"]["state_sha256"]
        )
        return
    paid = sum(map(cost, rows))
    limit = None
    if n is None:
        limit = sum(map(cost, read(source(folder, t, g, "reliable").with_name(logs.name))))
        if path.with_name("overflow.json.gz").exists() or paid == limit:
            assert (
                _digest(read(source(folder, t, g, "matched")))
                == rows[-1]["training"]["after"]["state_sha256"]
            )
            return
        assert paid < limit
    if rows:
        if _digest(read(path)) != rows[-1]["training"]["after"]["state_sha256"]:
            raise ValueError(f"unmatched working checkpoint: {path}")
    elif path.exists():
        raise ValueError(f"unlogged checkpoint: {path}")
    while n is None or len(rows) < n:
        c = START[g] + len(rows)
        if c >= START[g] + 300:
            raise RuntimeError("unplanned case range")
        with TemporaryDirectory(dir=path.parent) as tmp:
            work = Path(tmp) / path.name
            start = path if rows else initial(t, g)
            log = run_episode(TASKS[t][0](c), work, ARMS[arm], source=start)
            assert log["training"]["loaded"]
            if limit and paid + cost(log) > limit:
                capture(path, folder, t, g, "matched")
                _save(path.with_name("overflow.json.gz"), log)
                break
            work.replace(path)
        rows.append(log)
        paid += cost(log)
        _save(logs, rows)
        print(arm, g, t, len(rows), paid, len(log["windows"][0]["updates"]), flush=True)
        if paid == limit:
            capture(path, folder, t, g, "matched")
            break
    if n:
        phase = f"r{n}" if arm == "reliable" else "original32"
        capture(path, folder, t, g, phase)


def train(folder, workers, resume=False):
    if resume:
        assert read(folder / "config.json.gz") == asdict(CFG)
        for t, g in GROUPS:
            assert read(initial(t, g)) == read(source(folder, t, g, "initial"))
    else:
        folder.mkdir(parents=True, exist_ok=False)
        _save(folder / "config.json.gz", asdict(CFG))
        for t, g in GROUPS:
            capture(initial(t, g), folder, t, g, "initial")
    with get_context("spawn").Pool(workers) as pool:
        for n in ROUNDS:
            list(pool.imap_unordered(block, [(folder, t, g, "reliable", n) for t, g in GROUPS]))
        list(pool.imap_unordered(block, [(folder, t, g, "original", 32) for t, g in GROUPS]))
        list(pool.imap_unordered(block, [(folder, t, g, "original", None) for t, g in GROUPS]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(args.folder, args.workers, args.resume)
