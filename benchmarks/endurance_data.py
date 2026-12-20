"""R162。校验同源续训的哈希链、预算边界和完整闭环，复用 R161 的逐步回放。"""

from dataclasses import asdict
from pathlib import Path
from shutil import copyfile

from experiments.diverse import _save, read
from experiments.endurance import CFG, GROUPS, ROUNDS, START, TASKS, cost, initial, source
from experiments.endurance_eval import jobs, output
from namp.training import _digest, _summary

from .reliable_data import training_rows, verify_main

STAGES = {"r32": ("r4", "r8", "r16"), "matched": ("original32",)}


def shorten(old, end):
    """中间快照复用同流末态的树前缀，只保存发生变化的旧节点，重建后核对完整摘要。"""
    assert len(old["tree"]) <= len(end["tree"])
    changed = []
    for i, node in enumerate(old["tree"]):
        final = end["tree"][i]
        assert node[:3] == final[:3] and node[5:] == final[5:]
        if node != final:
            changed.append([i, node])
    return dict(
        state={k: v for k, v in old.items() if k != "tree"},
        length=len(old["tree"]),
        changes=changed,
        digest=_digest(old),
    )


def restore(short, end):
    tree = end["tree"][: short["length"]]
    for i, old in short["changes"]:
        tree[i] = old
    snapshot = dict(**short["state"], tree=tree)
    assert _digest(snapshot) == short["digest"]
    return snapshot


def pack(folder, run):
    folder.mkdir(parents=True, exist_ok=False)
    copyfile(run / "config.json.gz", folder / "config.json.gz")
    for t, g in GROUPS:
        assert read(source(run, t, g, "initial")) == read(initial(t, g))
        for phase, earlier in STAGES.items():
            dest = source(folder, t, g, phase)
            dest.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source(run, t, g, phase), dest)
            final = read(dest)
            saved = {k: shorten(read(source(run, t, g, k)), final) for k in earlier}
            _save(dest.with_name("snapshots.json.gz"), saved)
            arm = "original" if phase == "matched" else "reliable"
            train = source(run, t, g, arm).with_name("train.json.gz")
            copyfile(train, dest.with_name(train.name))
            extra = train.with_name("overflow.json.gz")
            if extra.exists():
                copyfile(extra, dest.with_name(extra.name))
    for mode in ("valid", "test", "probe"):
        _save(folder / f"{mode}.json.gz", [read(output(j)) for j in jobs(run, mode)])


def archive(folder, tables):
    """逐流加载。大树核验后释放，仅保留冻结方向打分用的 C 权重和哈希。"""
    assert read(folder / "config.json.gz") == asdict(CFG)
    models = {}
    for t, g in GROUPS:
        before = read(initial(t, g))
        start = _summary(before)
        models[t, g, "initial"] = (start["state_sha256"], before["weights"])
        for phase, earlier in STAGES.items():
            path = source(folder, t, g, phase)
            end = read(path)
            snapshots = read(path.with_name("snapshots.json.gz"))
            assert set(snapshots) == set(earlier)
            arm = "original" if phase == "matched" else "reliable"
            logs = read(path.with_name("train.json.gz"))
            n = len(logs)
            assert ROUNDS[-1] <= n < 300
            cases = range(START[g], START[g] + n)
            steps = training_rows(t, g, arm, start, cases, logs, path)
            for i, (row, pairs) in enumerate(steps, 1):
                tables["train"].append(
                    dict(
                        **row,
                        episode=i,
                        priority=sum(p["priority"] for p in pairs),
                        weight=sum(p["weight"] for p in pairs),
                        conflict=sum(p["conflict"] for p in pairs)
                        if arm == "reliable"
                        else None,
                    )
                )
            for k in (*earlier, phase):
                state = end if k == phase else restore(snapshots[k], end)
                index = n if k == phase else (32 if k == "original32" else int(k[1:]))
                summary = _summary(state)
                assert summary == logs[index - 1]["training"]["after"]
                models[t, g, k] = (summary["state_sha256"], state["weights"])
            if phase == "r32":
                assert n == ROUNDS[-1]
                cap = sum(map(cost, logs))
                continue
            paid = sum(map(cost, logs))
            assert paid <= cap
            extra = path.with_name("overflow.json.gz")
            unused = 0
            if paid < cap:
                excluded = read(extra)
                assert excluded["training"]["before"] == _summary(end)
                unused = cost(excluded)
                assert paid + unused > cap
                (w,) = excluded["windows"]
                verify_main(TASKS[t][0](cases.stop), w["steps"], excluded)
                assert sum(p["alt"]["calls"] for p in w["pairs"]) + excluded["calls"] == unused
            else:
                assert not extra.exists()
            tables["budgets"].append(
                dict(
                    task=t,
                    stream=g,
                    cap=cap,
                    original32=sum(map(cost, logs[:32])),
                    matched=paid,
                    episodes=n,
                    fraction=paid / cap,
                    excluded_calls=unused,
                )
            )
    return models


def records(folder: Path, mode):
    for spec, log in zip(jobs(folder, mode), read(folder / f"{mode}.json.gz"), strict=True):
        _, t, g, phase, c = spec
        assert t == log["task"] and c == log["case"]
        if g is not None:
            assert (g, phase) == (log["stream"], log["phase"])
        yield log


def control(folder, mode, models):
    for log in records(folder, mode):
        t, g, phase, case = (log[k] for k in ("task", "stream", "phase", "case"))
        assert log["source"] == models[t, g, phase][0]
        env = TASKS[t][0](case)
        reward = verify_main(env, log["steps"], log)
        yield (
            dict(
                split=mode,
                task=t,
                stream=g,
                phase=phase,
                case=case,
                discounted=reward,
                success=int(not env.event(env.s)),
                calls=log["calls"],
                steps=env.steps,
            ),
            log["steps"],
        )
