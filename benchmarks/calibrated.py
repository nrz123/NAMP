"""R152 校验训练接力、冻结评测、配对差值和早期动作重放。"""

import argparse
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks.diverse import baseline, check, search, training
from benchmarks.flight_trials import verify_csv
from benchmarks.horizon_lp import first_loss
from benchmarks.horizons import beam, outcome, summarize
from benchmarks.preview import label_case, stored
from benchmarks.return_scale import discounted
from experiments.calibrated import (
    ARCHIVE,
    OLD,
    PREVIOUS,
    REPLAY,
    STREAMS,
    TASKS,
    TEST,
    donor,
    schedule,
    transfer,
)
from experiments.diverse import CFG, _save, read

CONTROLS = ("greedy", "look2", "look3", "beam12")


def two_step(env):
    return search(env, env.s, min(2, env.limit - env.steps))[1]


def batches(folder, task, pack):
    yield (
        "replay",
        "original",
        PREVIOUS / "a",
        OLD,
        read(PREVIOUS / "a" / task / "after.json.gz"),
    )
    for group, phase, cases, tasks in schedule():
        batch = stored(folder / group, task, phase, cases, pack)
        method = "before" if group == "a" and phase == "before" else group
        yield "test", method, folder / group, tasks, batch[: len(TEST)]
        if len(batch) > len(TEST):
            yield "replay", method, folder / group, tasks, batch[len(TEST) :]
    for phase in CONTROLS:
        policy = {"look2": two_step, "beam12": beam}.get(phase)
        logs = [baseline(task, phase, c, tasks=OLD, policy=policy) for c in TEST]
        yield "test", phase, folder / "a", OLD, logs


def episode(root, tasks, label, method, log, replan):
    task, c = label["task"], label["case"]
    x = check(
        root,
        task,
        log["phase"],
        c,
        log,
        replan,
        tasks=tasks,
        controls=CONTROLS,
        classify=outcome,
    )
    env = OLD[task][0](c)
    path = log["path"]
    loss = forced = None
    if label["feasible"] and not x["success"]:
        loss, forced = first_loss(env, path)
    assert not x["success"] or label["feasible"]
    if method in CONTROLS:
        assert not x["success"] or label["grid_feasible"]
    ret = discounted(env, [s["state"] for s in path])
    assert ret > 0 if x["success"] else ret < 0
    m = log.get("metrics", {})
    if method in ("a", "b", "before"):
        assert m["calibration_calls"] >= len(env.actions) * x["steps"]
    x["phase"] = method
    return dict(
        split=label["split"],
        **x,
        feasible=label["feasible"],
        first_loss=loss,
        forced_by=forced,
        trajectory_return=round(ret, 10),
        extra=m.get("calibration_calls", 0),
        changes=m.get("raw_rank_changes", 0),
        tail_changes=m.get("tail_rank_changes", 0),
        iterations=m.get("complete_iterations", 0),
    )


def contrasts(pairs):
    """以种子为单位，将四项同幅度试验一起重采样。"""
    draws = np.random.default_rng(152).integers(len(TEST), size=(20000, len(TEST)))
    group = {(r["case"], r["task"]): r for r in pairs if r["split"] == "test"}
    for c in TEST:
        assert len({group[c, t]["amplitude"] for t in OLD}) == 1
    for left, right in [
        ("before", "original"),
        ("a", "original"),
        ("a", "before"),
        ("b", "a"),
        *(("a", m) for m in CONTROLS),
    ]:
        delta = np.array([[group[c, t][left] - group[c, t][right] for t in OLD] for c in TEST])
        vals = delta.mean(axis=1)[draws].mean(axis=1)
        lo, hi = np.quantile(vals, [0.025, 0.975])
        yield dict(
            left=left,
            right=right,
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            ties=int((delta == 0).sum()),
            delta_pp=100 * delta.mean(),
            low_pp=100 * lo,
            high_pp=100 * hi,
        )


def audit(folder, pack, replan):
    config = folder / "config.json.gz"
    if pack:
        _save(config, asdict(CFG))
    assert read(config) == read(PREVIOUS / "config.json.gz") == asdict(CFG)
    train, episodes, pairs, summary = [], [], [], []
    early = {(r["task"], r["case"], r["step"]): r for r in read(folder / "early.json.gz")}
    for task in OLD:
        assert read(folder / "original" / task / "start.json.gz") == transfer(task, "original")
        for group, cases in STREAMS.items():
            logs = training(
                folder / group,
                task,
                tasks=TASKS,
                cases=cases,
                start=partial(transfer, group=group),
                previous=partial(donor, group=group),
                outcome=outcome,
            )
            train.extend(dict(stream=group, **r) for r in logs)
        labels = {
            c: label_case(task, c, split)
            for split, cases in (("test", TEST), ("replay", REPLAY))
            for c in cases
        }
        for split, method, root, tasks, batch in batches(folder, task, pack):
            cases = TEST if split == "test" else REPLAY
            block = []
            for c, log in zip(cases, batch, strict=True):
                x = episode(root, tasks, labels[c], method, log, replan)
                if method == "original" and split == "test":
                    for k, s in enumerate(log["path"][:6], 1):
                        assert early.pop((task, c, k))["actual"] == s["action"][0]
                assert method not in labels[c]
                labels[c][method] = x["success"]
                block.append(x)
            summary.append(dict(split=split, **summarize(block)))
            episodes.extend(block)
            print(task, split, method, summary[-1]["success"], flush=True)
        for r in labels.values():
            for m in ("a", "b", *CONTROLS):
                if r["split"] == "replay":
                    r[m] = None
                else:
                    assert m in r
            pairs.append(r)
    assert not early
    for name, rows in [
        ("train", train),
        ("episodes", episodes),
        ("summary", summary),
        ("pairs", pairs),
        ("contrasts", list(contrasts(pairs))),
    ]:
        verify_csv(folder, name, rows, pack)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--replan", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack, args.replan)
