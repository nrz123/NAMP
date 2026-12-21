"""只通过隔离的实验上下文限制时间粗化或跨时刻传值，保留原始树键与头编号。"""

import argparse
from collections import Counter
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import resource178 as old
from experiments import resource178_common as common
from namp import regression, search
from namp.puct import PUCT
from namp.training import _save

ARCHIVE = old.ARCHIVE.parent / "portability179"
ARMS = "ABCDE"
NEW = range(179101, 179165)
STEP = old.STEP
base = old.base


def clock_limit(frame):
    h = float(frame.h[-1])
    ticks = int(round(1 / h))
    assert h * ticks == 1 and ticks > 0 and ticks & (ticks - 1) == 0 and frame.origin[-1] == 0
    return ticks.bit_length() - 1


def mask(exp, dirs, level, cap):
    after = np.asarray(dirs) + np.asarray(exp)
    room = np.array([3, 3, cap]) - after
    return (room.min(axis=1) >= 0) & (room.sum(axis=1) >= 2 - level)


def same_slot(projection, i, row):
    if row.inferred:
        return True
    assert row.action[0] == "abstract"
    return projection.lower.points[i][-1] == projection.lower.points[row.action[1]][-1]


@contextmanager
def rule(arm):
    assert arm in ARMS
    stats = Counter()
    rank = PUCT.rank
    choose = search.choose_direction
    match = regression._match

    def restrict(p, g, chain, **kwargs):
        assert p.c is base.CFG and p.c.max_exp == 3 and p.c.max_scales == 4
        depth = getattr(g, "audit_level", 0)
        cap = {"B": 0, "C": 1, "D": clock_limit(p.boundary.frame)}[arm]
        dirs = search.candidates(p, g.exp)
        allowed = mask(g.exp, dirs, depth, cap)
        assert allowed.any()

        def valid(node, prior, budget, exploration=0.0):
            scores, order = rank(node, prior, len(dirs), exploration)
            ids = order[allowed[order.numpy()]]
            stats["searches"] += 1
            stats["blocked_best"] += int(not allowed[order[0].item()])
            return scores, ids[:budget]

        with patch.object(PUCT, "rank", valid):
            credit = choose(p, g, chain, **kwargs)
        assert mask(g.exp, [credit.direction], depth, cap)[0]
        return credit

    def transfer(projection, graph, index, parent_row, tau):
        if not same_slot(projection, index, parent_row):
            stats["blocked_transfer"] += 1
            return None, 0.0
        return match(projection, graph, index, parent_row, tau)

    with (
        patch.object(search, "choose_direction", restrict if arm in "BCD" else choose),
        patch.object(regression, "_match", transfer if arm == "E" else match),
    ):
        yield stats


def run(g, c, a):
    with rule(a) as stats:
        r = old.run(g, c, "A12")
    r.update(arm=a, counts=dict(stats))
    if a in "BCD":
        assert stats["searches"] == 3 * sum(len(w["paths"]) for w in r["steps"])
    return r


@contextmanager
def branch(arm):
    with old.allocation("A12"), rule(arm):
        yield


def probe(g, c):
    with patch.object(common, "ARMS", ARMS), patch.object(common, "allocation", branch):
        return common.probe(g, c)


def job(spec):
    folder, g, c, a = spec
    path = folder / f"{g}_{c}_{a}.json.gz"
    if path.exists():
        return
    z = probe(g, c) if a == "probe" else run(g, c, a)
    _save(path, z)
    print(g, c, a, len(z.get("steps", z.get("options"))), z.get("counts"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--cases", nargs="+", type=int, default=NEW)
    parser.add_argument("--arms", nargs="+", default=[*ARMS, "probe"], choices=[*ARMS, "probe"])
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    specs = [(args.folder, g, c, a) for c in args.cases for g in "ab" for a in args.arms]
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, specs))
