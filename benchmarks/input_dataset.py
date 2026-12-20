"""把决策前记录与轨迹回报分开核验。训练只用 R156 的已归因方向对。"""

from dataclasses import asdict
from functools import lru_cache

import numpy as np
import torch
from scipy.sparse import csr_matrix

from benchmarks.input_audit import check_path, mean_value
from benchmarks.input_probe import groups, order
from experiments.diverse import _save, read
from experiments.input_features import PREVIOUS
from experiments.input_grid import TASK_ORDER
from experiments.input_peak import FRAME, REMAINING, tape
from experiments.input_replay import PRIOR
from experiments.input_trials import CASES, START
from experiments.ranking import CFG, STREAMS, TASKS
from namp.attention import AttentionPriorC
from namp.training import _digest
from namp.trajectory import contrast


def pack(folder, source):
    training = [
        item
        for t in TASKS
        for g in STREAMS
        for item in read(source / "train" / f"{t}_{g}.json.gz")
    ]
    _save(
        folder / "features.json.gz",
        dict(
            train=training,
            **{k: read(source / f"{k}.json.gz") for k in ("pair", "exact", "peak")},
        ),
    )
    fresh = [read(source / "new" / f"{t}_{c}.json.gz") for c in CASES for t in TASK_ORDER]
    _save(folder / "trials.json.gz", fresh)


@lru_cache(maxsize=12)
def load_net(t, g):
    data = read(PRIOR / g / t / "learner.json.gz")
    net = AttentionPriorC(3, CFG.c_window, CFG.seed)
    net.restore_weights(data["weights"])
    return net, _digest(data)


@torch.no_grad()
def embed(net, matrix):
    context = []
    handle = net.out.register_forward_pre_hook(
        lambda module, args: context.append(args[0].numpy().copy())
    )
    try:
        logits = net(csr_matrix(matrix)).numpy()
    finally:
        handle.remove()
    return context[0], logits


def check_input(matrix, snapshot):
    # 重新构造实际 C 坐标。窗口外的非零格点保留，只在矩阵中压缩坐标。
    pts = snapshot["points"]
    assert matrix[-1][-1] == -1 and len(pts) == len(matrix) - 1
    assert np.max(np.abs(snapshot["delta"])) <= 0.5000000001
    for p, row in zip(sorted(pts, key=lambda a: a["loc"]), matrix[:-1], strict=True):
        coords = np.array(p["loc"], float)
        radius = CFG.c_window // 2
        far = abs(coords) > radius
        v = coords[far]
        coords[far] = np.sign(v) * radius * (1 + np.log(abs(v) / radius))
        assert np.allclose(coords, row[:-1], rtol=0, atol=1e-12)
        assert p["mass"] == row[-1] and row[-1] > 0
        assert p["edge_var"] >= 0 and (p["var"] is None or p["var"] >= 0)


def observation(kind, row, snapshot, **extra):
    task = row["task"]
    group = row.get("stream", row.get("origin", "a"))
    net, sha = load_net(task, group)
    check_input(row["matrix"], snapshot)
    hidden, logits = embed(net, row["matrix"])
    if kind in ("peak", "exact", "new"):
        assert row["source"] == sha
    return dict(
        kind=kind,
        task=task,
        stream=group,
        case=row.get("case", FRAME),
        side=row.get("side", 0),
        step=row.get("step", 0),
        heads=row["heads"],
        snapshot=snapshot,
        matrix=row["matrix"],
        hidden=hidden,
        logits=logits,
        blocks=groups(snapshot),
        **extra,
    )


def fresh(r):
    t, c, step = r["task"], r["case"], r["step"]
    assert r["stream"] == "ab"[(c - CASES.start) % 2]
    ranking = order(r["prior"], r["scores"])
    assert ranking[: CFG.search_budget].tolist() == r["shortlist"]
    assert r["policy"] == r["choices"][ranking[0]]
    assert max(r["scores"]) < CFG.fuse_score
    assert len(r["paths"]) == len(set(map(tuple, r["choices"]))) == len(set(r["heads"])) == 10
    q, success = [], []
    for path in r["paths"]:
        env = TASKS[t][0](c)
        assert step == (START[t] if c < 158105 else env.limit - 8)
        env.s[2] = env.steps = step
        assert env.s.tolist() == r["state"]
        check_path(env, path)
        q.append(contrast(path["rewards"], [0], env.limit - step, env.gamma, CFG.window)[2])
        success.append(int(not env.event(env.s)))
    return observation(
        "new",
        r,
        r["features"],
        q=np.array(q),
        success=success,
        scores=r["scores"],
        prior=r["prior"],
    )


def peak_values(rows):
    for i in range(0, len(rows), 10):
        first = rows[i]
        t, side = first["task"], first["side"]
        q = []
        for j, r in enumerate(rows[i : i + 10]):
            assert (r["task"], r["side"], r["index"]) == (t, side, j)
            values = []
            for trial in r["trials"]:
                env = TASKS[t][0](FRAME)
                env.steps = env.limit - REMAINING[t]
                env.s = np.array(r["state"])
                env.noise = tape(env, trial["seed"])
                check_path(env, trial)
                values.append(
                    contrast(trial["rewards"], [0], REMAINING[t], env.gamma, CFG.window)[2]
                )
            q.append(np.mean(values))
        yield first, np.array(q)


def dataset(folder):
    assert asdict(CFG) == read(PRIOR / "config.json.gz")
    data = read(folder / "features.json.gz")
    out = []
    for kind in ("train", "pair"):
        source = (
            PREVIOUS / "historical.json.gz" if kind == "train" else PRIOR / "preference.json.gz"
        )
        for r, x in zip(read(source), data[kind], strict=True):
            if kind == "pair":
                env = TASKS[r["task"]][0](r["case"])
                for key in ("main", "alt"):
                    check_path(TASKS[r["task"]][0](r["case"]), r[key])
                gap = contrast(
                    r["main"]["rewards"], r["alt"]["rewards"], env.limit, env.gamma, CFG.window
                )[2]
            else:
                gap = r["gap"]
            out.append(observation(kind, r, x, gap=gap, target=r["target"], other=r["other"]))
    for r, x in zip(read(PREVIOUS / "exact.json.gz"), data["exact"], strict=True):
        out.append(
            observation("exact", r, x, q=np.array([mean_value(r, b) for b in r["branches"]]))
        )
    for (r, q), x in zip(
        peak_values(read(PREVIOUS / "peak.json.gz")), data["peak"], strict=True
    ):
        out.append(observation("peak", r, x, q=q))
    rows = read(folder / "trials.json.gz")
    assert [(r["case"], r["task"]) for r in rows] == [(c, t) for c in CASES for t in TASK_ORDER]
    out.extend(fresh(r) for r in rows)
    assert len(out) == 455 + 72 + 48 + 4 + 48
    assert not {r["case"] for r in out if r["kind"] == "train"} & {
        r["case"] for r in out if r["kind"] != "train"
    }
    return out
