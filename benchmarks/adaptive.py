"""逐轮搜索审计。先按同一初态配对，再单独审计尚未分叉的决策状态。"""

import argparse
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks.diverse import training
from benchmarks.flight_trials import check_state, verify_csv
from benchmarks.horizon_lp import feasible, first_loss
from benchmarks.horizons import outcome
from benchmarks.preview import label_case, stored
from experiments.adaptive import (
    ARCHIVE,
    CFG,
    FIXED,
    METHODS,
    PREVIOUS,
    STREAMS,
    TASKS,
    TEST,
    cases,
    donor,
    frozen,
)
from experiments.diverse import _save, read
from namp.training import _digest


def validate_training(
    folder,
    t,
    g,
    *,
    tasks=TASKS,
    streams=STREAMS,
    source=donor,
    initial=None,
    cfg=CFG,
    outcome=outcome,
):
    parent = folder / g / t
    start = partial(source, group=g)
    rows = training(
        folder / g,
        t,
        tasks=tasks,
        cases=streams[g],
        start=partial(initial, group=g) if initial else lambda task: read(start(task)),
        previous=start,
        outcome=outcome,
    )
    for row, r in zip(rows, read(parent / "train.json.gz"), strict=True):
        m = r["metrics"]
        assert m["direction_searches"] == m["complete_iterations"]
        rounds = []
        offset = 0
        for w in r["windows"]:
            n = 0
            for s in w["steps"]:
                for item in s["passes"]:
                    assert item["search"] and item["priors"] == len(item["path"])
                    n += item["priors"]
            assert n == w["credits"]
            pair = w["pair"]
            if pair:
                rounds.append(pair["iteration"])
                j = pair["step"] - offset - 1
                assert 0 <= j < len(w["steps"])
                paths = w["steps"][j]["passes"][pair["iteration"] - 1]["path"]
                idx = pair["level"] - 1
                prev = paths[idx - 1] if idx else [0] * len(paths[idx])
                assert np.subtract(paths[idx], prev).tolist() == pair["direction"]
                assert pair["alternative"] != pair["direction"]
            offset += len(w["steps"])
        assert len(rounds) == row["pairs"]
        yield dict(
            stream=g,
            **row,
            later=sum(i > 1 for i in rounds),
            extra=sum(i > cfg.value_iterations for i in rounds),
        )


def validate_episode(
    folder, t, c, phase, r, label, replan, *, tasks=TASKS, methods=METHODS, run=frozen
):
    g, name, cfg = methods[phase]
    src = folder / g / t / f"{name}.json.gz"
    assert (r["task"], r["case"], r["phase"]) == (t, c, phase)
    assert r["source"] == _digest(read(src))
    if replan:
        assert _digest(r) == _digest(run(t, c, phase, src))
    m = r["metrics"]
    env = tasks[t][0](c)
    path = r["path"]
    rounds = changes = priors = changed_steps = 0
    for s in path:
        ps = s["paths"]
        assert (
            cfg.value_iterations <= len(ps) <= cfg.value_iterations + cfg.root_extra_iterations
        )
        diff = sum(a != b for a, b in zip(ps, ps[1:]))
        changed_steps += int(diff > 0)
        changes += diff
        rounds += len(ps)
        priors += sum(len(p) for p in (ps if cfg.dynamic_scales else ps[:1]))
        for p in ps:
            assert 0 < len(p) < cfg.max_scales
            last = np.zeros(len(env.feat(env.s)))
            for e in p:
                e = np.asarray(e)
                assert np.all(e >= last) and np.any(e > last) and np.max(e) <= cfg.max_exp
                last = e
        assert np.isfinite([s["raw"], s["score"]]).all()
        check_state(env, s)
    assert rounds == m["complete_iterations"]
    assert m["direction_searches"] == (rounds if cfg.dynamic_scales else len(path))
    assert changes == m.get("path_changes", 0)
    if cfg.dynamic_scales:
        assert priors == m["prior_calls"]
    assert r["calls"] == cfg.warmup + len(env.actions) + sum(
        m.get(k, 0) for k in ("oracle_samples", "calibration_calls", "verification_calls")
    )
    status = outcome(t, env)
    success = int(status == "safe")
    assert not success or label["feasible"]
    loss = forced = None
    if not success and label["feasible"]:
        loss, forced = first_loss(tasks[t][0](c), path)
    return dict(
        split=label["split"],
        task=t,
        case=c,
        phase=phase,
        success=success,
        steps=env.steps,
        outcome=status,
        feasible=label["feasible"],
        grid=label["grid_feasible"],
        first_loss=loss,
        forced_by=forced,
        calls=r["calls"],
        iterations=rounds,
        searches=m["direction_searches"],
        priors=priors,
        changes=changes,
        changed_steps=changed_steps,
        tree_hits=m.get("restored_puct_context_hits", 0),
        **{
            k: m.get(k, 0)
            for k in ("exact_reuses", "fine_hints", "overlap_hints", "sign_conflicts")
        },
    )


def compare(t, c, left, right):
    """逐一比较相同物理前缀。首次动作分叉的决策仍有相同出发状态。"""
    env = TASKS[t][0](c)
    for k, (a, b) in enumerate(zip(left["path"], right["path"]), 1):
        labels = np.array(
            [feasible(env, env.predict(env.s, u), env.limit - k) for u in env.actions]
        )
        fields = {}
        for prefix, item in (("fixed", a), ("dynamic", b)):
            for kind in ("raw", "score"):
                fields[f"{prefix}_{kind}"] = int(labels[np.argmax(item[kind])])
            fields[f"{prefix}_executed"] = int(
                feasible(env, env.predict(env.s, item["action"]), env.limit - k)
            )
            fields[f"{prefix}_false_negative"] = int(
                np.sum(labels & (np.array(item["raw"]) <= 0))
            )
            fields[f"{prefix}_false_positive"] = int(
                np.sum(~labels & (np.array(item["raw"]) >= 0))
            )
        yield dict(
            task=t,
            case=c,
            step=k,
            mixed=int(labels.any() and not labels.all()),
            viable=int(sum(labels)),
            **fields,
        )
        if a["action"] != b["action"]:
            break
        check_state(env, a)
        assert a["state"] == b["state"]


def audit(folder, pack, replan):
    config = folder / "config.json.gz"
    if pack:
        _save(config, asdict(CFG))
    assert (
        read(config)
        == asdict(CFG)
        == dict(read(PREVIOUS / "config.json.gz"), dynamic_scales=True)
    )
    assert asdict(FIXED) == read(PREVIOUS / "config.json.gz")
    train, episodes, pairs, roots = [], [], [], []
    for t in TASKS:
        for g in STREAMS:
            train.extend(validate_training(folder, t, g))
        logs = {
            phase: stored(folder / g, t, phase, cases(t), pack)
            for phase, (g, _, _) in METHODS.items()
        }
        for i, c in enumerate(cases(t)):
            label = label_case(t, c, "test" if c in TEST else "replay")
            for phase, batch in logs.items():
                row = validate_episode(folder, t, c, phase, batch[i], label, replan)
                label[phase] = row["success"]
                episodes.append(row)
            pairs.append(label)
            if c in TEST:
                roots.extend(compare(t, c, logs["fixed"][i], logs["before"][i]))
        print(
            t,
            [
                sum(
                    x["success"]
                    for x in episodes
                    if x["split"] == "test" and x["task"] == t and x["phase"] == m
                )
                for m in METHODS
            ],
            flush=True,
        )
    for name, rows in [
        ("train", train),
        ("episodes", episodes),
        ("pairs", pairs),
        ("prefix", roots),
    ]:
        verify_csv(folder, name, rows, pack)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--replan", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack, args.replan)
