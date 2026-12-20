"""重放 R151 的首次失去可行延续点。离线只读观测，不给规划器提供标签。"""

import argparse
import csv
from collections import defaultdict
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.diverse import search
from benchmarks.flight_trials import verify_csv
from benchmarks.horizon_lp import feasible
from experiments.bounded import ARCHIVE, TASKS, TEST
from experiments.calibrated import TEST as FRESH
from experiments.diverse import CFG, _save, read
from namp.calibration import blend, grid_prefix, physical_prefix
from namp.coordinates import project
from namp.planner import Planner
from namp.training import training_session
from scenarios.bounded import HIGH, LOW


def projected(levels, scale, n):
    """粗层没有同编号动作。将细层每个动作的后继逐级上投，仅作诊断读数。"""
    fine, upper = levels[0], levels[scale]
    root = fine.root
    q = fine.b[root, :n].copy()
    for j, row in enumerate(fine.rows[root][:n]):
        for lab, weight in row.coefficient.items():
            kind, p = fine.resolve(root, lab)
            if kind not in ("known", "unknown"):
                continue
            if kind == "known":
                p = fine.points[p]
            for i in range(scale):
                p = project(p, levels[i].exp, levels[i + 1].exp)
            k = upper.point_ix.get(p)
            v = upper.read(k) if k is not None else upper.store.get(p, 0)
            q[j] += weight * CFG.scale_decay**scale * v
    return q


class Trace:
    def __init__(self, actions):
        self.actions = actions
        self.rounds = []

    def __call__(self, levels, graph, stage):
        scale = levels.index(graph)
        n = len(self.actions)
        if stage == "begin" and scale == len(levels) - 1:
            self.rounds.append([{} for _ in levels])
        if scale:
            q = projected(levels, scale, n)
        else:
            self.fine = graph
            i = graph.root
            assert [r.action for r in graph.rows[i][:n]] == list(self.actions)
            if stage == "begin":
                b = graph.b[i, :n]
                self.rounds[-1][0]["sample"] = (
                    b + [r.cost for r in graph.rows[i][:n]]
                ).tolist()
                self.rounds[-1][0]["cost"] = b.tolist()
            q = graph.scores(i)[:n]
        self.rounds[-1][scale][stage] = q.tolist()


def finite(env, graph, actions):
    """同一时域、零尾值。只用代表动作，同时排除外部历史缓存和连续拟合。"""
    n = len(actions)
    v = np.zeros(graph.n)
    records = []
    for h in range(1, min(5, env.limit - env.steps) + 1):
        ref = []
        for u in actions:
            nxt = env.predict(env.s, u)
            event = env.event(nxt)
            r = event or env.waypoint_reward(nxt)
            if h > 1 and not event:
                r += env.gamma * search(env, nxt, h - 1)[0]
            ref.append(env.gamma * r)
        q = graph.D[:, :n] @ v + graph.b[:, :n]
        v = q.max(axis=1)
        records.append(dict(ref=ref, grid=q[graph.root].tolist()))
    return records


def score_probe(env, trace, d):
    """固定决策前状态、同一组动作和同一张图。分别计算可达性、物理短前缀和校准分。"""
    actions, raw = zip(*d.candidates)
    left = env.limit - env.steps
    labels = [int(feasible(env, env.predict(env.s, u), left - 1)) for u in actions]
    prefix, live = physical_prefix(env, env.s, actions, env.gamma, left)
    grid = grid_prefix(trace.fine, len(actions), len(env.actions))
    corrected = blend(prefix, live, raw - grid, env.gamma * (HIGH - LOW) / 8)
    return dict(
        actions=[u[0] for u in actions],
        labels=labels,
        actual=d.action[0],
        scores=list(raw),
        prefix=prefix.tolist(),
        grid=grid.tolist(),
        corrected=corrected.tolist(),
    )


def replay(rows):
    t, c, k = rows[0]["task"], int(rows[0]["case"]), int(rows[0]["step"])
    parent = ARCHIVE / "a" / t
    saved = read(parent / "after.json.gz")[c - TEST.start]
    env = TASKS["a"][t][0](c)
    p = Planner(env, CFG)
    trace = Trace(p.actions)
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "temp.gz", source=parent / "learner.json.gz") as (
            info,
            _,
        ),
    ):
        assert info["before"]["state_sha256"] == saved["source"]
        for i in range(k):
            if i % CFG.window == 0:
                p.branch += 1
            if i == k - 1:
                p.observe_backup = trace
            d = p.plan()
            entry = saved["path"][i]
            assert list(d.action) == entry["action"] and d.passes[0]["path"] == entry["path"]
            if i < k - 1:
                p.execute(d)
                assert env.s.tolist() == entry["state"]
        assert [(float(r["action"]), float(r["q"])) for r in rows] == [
            (u[0], q) for u, q in d.candidates
        ]
        probe = score_probe(env, trace, d)
        assert probe["labels"] == [int(r["viable"]) for r in rows]
        horizons = finite(env, trace.fine, p.actions)
        assert probe["prefix"][:5] == horizons[1]["ref"]
        assert np.allclose(probe["grid"][:5], horizons[1]["grid"])
        return dict(task=t, case=c, step=k, **probe, rounds=trace.rounds, finite=horizons)


def early(spec):
    """预先固定为每例前六步（若提前失败则停止）。不根据结果选取决策。"""
    task, case = spec
    env = TASKS["a"][task][0](case)
    p = Planner(env, CFG)
    source = ARCHIVE / "a" / task / "learner.json.gz"
    logs = []
    with TemporaryDirectory() as tmp, training_session(p, Path(tmp) / "temp.gz", source=source):
        for i in range(6):
            if i % CFG.window == 0:
                p.branch += 1
            trace = Trace(p.actions)
            p.observe_backup = trace
            d = p.plan()
            # 额外诊断只读物理模型，独立副本的计数不进入正式评测。
            probe = score_probe(deepcopy(env), trace, d)
            first, final = trace.rounds[0][0], trace.rounds[-1][0]
            logs.append(
                dict(
                    task=task,
                    case=case,
                    step=i + 1,
                    **probe,
                    sample=first["sample"],
                    cost=first["cost"],
                    begin=first["begin"],
                    inherit=first["inherit"],
                    one=first["0"],
                    last_begin=final["begin"],
                    last_inherit=final["inherit"],
                    end=final["0"],
                )
            )
            if p.execute(d):
                break
    return logs


def measures(records):
    """同一状态至少有一个可行动作和一个不可行动作时，才有区分可行性的排序问题。"""
    for r in records:
        labels = r["labels"]

        def viable(q):
            return labels[np.argmax(q)]

        steps = 25 - r["step"]
        weights = 0.97 ** np.arange(1, steps + 1)
        low = LOW * sum(weights)
        high = HIGH * sum(weights[:-1]) - weights[-1]
        assert high < 0 < low
        q = np.array(r["scores"][:5])
        mask = np.array(labels[:5], bool)
        diff = np.subtract(r["grid"][:5], r["prefix"][:5])
        yield dict(
            task=r["task"],
            case=r["case"],
            step=r["step"],
            mixed=int(any(mask) and not all(mask)),
            viable=int(mask.sum()),
            under=int((q[mask] < low).sum()),
            over=int((q[~mask] > high).sum()),
            bias=float(diff.mean()),
            mae=float(abs(diff).mean()),
            **{
                k: viable(r[k])
                for k in (
                    "sample",
                    "cost",
                    "begin",
                    "inherit",
                    "one",
                    "last_begin",
                    "last_inherit",
                    "end",
                )
            },
            **{k: viable(r[k][:5]) for k in ("grid", "prefix", "scores", "corrected")},
            raw_all=viable(r["scores"]),
            corrected_all=viable(r["corrected"]),
            actual=labels[r["actions"].index(r["actual"])],
        )


def main(folder, workers, pack):
    groups = defaultdict(list)
    with (ARCHIVE / "roots.csv").open() as f:
        for r in csv.DictReader(f):
            groups[r["task"], r["case"]].append(r)
    with get_context("spawn").Pool(workers) as pool:
        results = pool.map(replay, groups.values(), chunksize=1)
        probes = pool.map(early, [(t, c) for t in TASKS["a"] for c in FRESH], chunksize=1)
    for r in results:
        first, last = r["rounds"][0][0], r["rounds"][-1][0]
        r.update(
            sample=first["sample"],
            cost=first["cost"],
            begin=first["begin"],
            inherit=first["inherit"],
            one=first["0"],
            last_begin=last["begin"],
            last_inherit=last["inherit"],
            end=last["0"],
        )
    records = [r for g in probes for r in g]
    extra = folder / "early.json.gz"
    if pack:
        _save(extra, records)
    assert read(extra) == records
    verify_csv(folder, "probes", list(measures(results + records)), pack)
    target = folder / "layers.json.gz"
    if pack:
        _save(target, results)
    assert read(target) == results
    print(len(results), "verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    main(args.folder, args.workers, args.pack)
