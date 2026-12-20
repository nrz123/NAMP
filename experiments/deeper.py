"""R135 无人机加深搜索。按完整回合续训，训练前后分别冻结评测。"""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.continuation import HOLDOUT, RESULT, evaluate, read
from namp import FixedConfig as Config
from namp import run_episode
from namp.training import _digest, _exclusive, _save
from scenarios.navigation import DroneGates

# 保留旧实验的全局默认值。扩大链深和格点预算，同时允许多选一次粗化方向。
DEEP = Config(
    paired_feedback=False, depth=24, budget=28, budget_cap=36, max_scales=4, verify_unknown=True
)
FIRST, COUNT = 132049, 64


def train_case(case, state, config, folder, peak):
    env = DroneGates(case, gate_anchor_peak=peak)
    start = env.s.tolist()
    # 窗口提交只写临时副本。中断后从本回合开始前的 C 和树重新执行，不重复结算。
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / "base.json.gz"
        _save(path, state)
        row = run_episode(env, path, config)
        updated = read(path)
    row["gate_anchor_peak"] = peak
    row.update(task="drone", arm="deep", case=case, start=start, outcome=env.outcome(env.s))
    return row, updated


def frozen(folder, name, source, config, peak):
    target = folder / f"{name}.json.gz"
    if not target.exists():
        rows = []
        for case in HOLDOUT:
            row = evaluate(case, source, config, gate_anchor_peak=peak)
            print(name, case, len(row["steps"]), row["outcome"], flush=True)
            rows.append(row)
        _save(target, rows)
    else:
        rows = read(target)
    digest = _digest(read(source))
    if [r["case"] for r in rows] != list(HOLDOUT) or any(
        r["start"] != digest or r.get("gate_anchor_peak", 0.0) != peak for r in rows
    ):
        raise ValueError(f"mismatched evaluation: {target}")


def run(folder, source=RESULT, first=FIRST, count=COUNT, config=DEEP, *, gate_anchor_peak=0.0):
    if not 0 <= gate_anchor_peak <= 1:
        raise ValueError("gate_anchor_peak must lie in [0, 1]")
    if first < 1 or count < 1 or (first < HOLDOUT.stop and first + count > HOLDOUT.start):
        raise ValueError("invalid range or overlap with held-out cases")
    if folder.resolve() == source.resolve():
        raise ValueError("output must differ from the source")
    origin = source / "base.json.gz"
    initial = read(origin)
    settings = dict(first=first, count=count, config=asdict(config), source=_digest(initial))
    settings["gate_anchor_peak"] = gate_anchor_peak
    folder.mkdir(parents=True, exist_ok=True)
    with _exclusive(folder / "run.json.lock"):
        progress = folder / "progress.json.gz"
        if progress.exists():
            batch = read(progress)
            # 旧断点缺少新增的可选项。只给旧配置补默认值，不能借恢复之机改变参数。
            batch["settings"].setdefault("gate_anchor_peak", 0.0)
            stored = batch["settings"]["config"]
            stored.setdefault("root_extra_iterations", 0)
            stored.setdefault("independent_interp", False)
            stored.setdefault("paired_feedback", False)
            stored.setdefault("puct_exploration", 0.1)
            if batch["settings"] != settings:
                raise ValueError("resume requires the original cases, checkpoint and config")
        else:
            if any(folder.glob("*.gz")):
                raise FileExistsError("use a new folder for this batch")
            batch = dict(settings=settings, rows=[], state=initial)
            _save(progress, batch)

        rows = batch["rows"]
        previous = rows[-1]["training"]["after"]["state_sha256"] if rows else settings["source"]
        expected = list(range(first, first + len(rows)))
        if len(rows) > count or [r["case"] for r in rows] != expected:
            raise ValueError("inconsistent case sequence")
        if _digest(batch["state"]) != previous:
            raise ValueError("inconsistent progress")
        for case in range(first + len(rows), first + count):
            row, state = train_case(case, batch["state"], config, folder, gate_anchor_peak)
            info = row["training"]
            if not info["loaded"] or info["before"]["state_sha256"] != previous:
                raise RuntimeError("interrupted training stream")
            previous = _digest(state)
            if info["after"]["state_sha256"] != previous:
                raise RuntimeError("checkpoint differs from episode log")
            rows.append(row)
            batch["state"] = state
            # 日志和参数一起原子替换。重启时只读这一份进度文件。
            _save(progress, batch)
            print(f"{len(rows)}/{count}", case, row["steps"], row["outcome"], flush=True)

        final = folder / "base.json.gz"
        _save(final, batch["state"])
        _save(folder / "base_episodes.json.gz", rows)
        frozen(folder, "before", origin, config, gate_anchor_peak)
        frozen(folder, "after", final, config, gate_anchor_peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, help="上批结果目录，默认从 R134 末态继续")
    parser.add_argument("--first", type=int)
    parser.add_argument("--count", type=int, default=COUNT, help="连续训练回合数")
    parser.add_argument("--depth", type=int, default=DEEP.depth, help="每条链最多推演的层数")
    parser.add_argument(
        "--max-scales", type=int, default=DEEP.max_scales, help="含细层的尺度数上限"
    )
    parser.add_argument("--budget", type=int, default=DEEP.budget, help="细图初始格点预算")
    parser.add_argument("--budget-cap", type=int, default=DEEP.budget_cap, help="细图格点上限")
    args = parser.parse_args()
    if args.source and args.first is None:
        parser.error("--source requires --first")
    run(
        args.output,
        args.source or RESULT,
        FIRST if args.first is None else args.first,
        args.count,
        replace(
            DEEP,
            depth=args.depth,
            max_scales=args.max_scales,
            budget=args.budget,
            budget_cap=args.budget_cap,
        ),
    )
