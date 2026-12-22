"""跨进程持续训练。只持久化 C 与 PUCT 学习状态，环境和本轮价值表独立。"""

import gzip
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .attention import SparseChain, output_heads
from .puct import PUCT


def _encode(obj):
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=lambda x: x.tolist(),
    ).encode("utf-8")


def _digest(obj):
    return hashlib.sha256(_encode(obj)).hexdigest()


def _identity(p):
    # 任务描述由场景提供，网络尺寸与表示版本由核心补充。
    identity = dict(
        **p.boundary.env.training_identity(),
        actions=p.actions,
        dim=p.d,
        revision=112,
        window=p.c.c_window,
        max_exp=p.c.max_exp,
        use_b=p.c.use_b,
    )
    return json.loads(_encode(identity))


def _array(values, shape):
    x = np.asarray(values, dtype=float)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"invalid checkpoint array, expected {shape}")
    return x


def _snapshot(p, identity, updates):
    tree = []
    for (exp, summary, directions), node in p.tree.items():
        key = summary.entries
        # 每个方向保存累计访问量 n 与累计回报 w。先验依赖当前 C，加载后按需重新推理。
        row = [exp, key, directions, node.visits.tolist(), node.returns.tolist()]
        if summary.context:
            row.append(summary.context)
        tree.append(row)
    state = dict(
        format=2 if any(len(row) == 6 for row in tree) else 1,
        identity=identity,
        branch=p.branch,
        # updates 是载入前已累计的次数，p.C.updates 只保存当前案例新增的训练记录。
        updates=updates + len(p.C.updates),
        weights=p.C.checkpoint_weights(),
        successful=p.successful_directions,
        tree=tree,
    )
    return state


def _restore(p, state, identity):
    if state["format"] not in (1, 2) or state["identity"] != identity:
        raise ValueError("incompatible training checkpoint")
    if state["format"] == 2 and not p.c.paired_feedback:
        raise ValueError("use a legacy checkpoint for legacy feedback")
    # 网络内部负责旧存档与 PyTorch 的矩阵方向转换，保留现有优化器的参数引用。
    p.C.restore_weights(state["weights"])
    p.successful_directions = [_array(v, (p.d,)) for v in state["successful"]]
    p.branch = state["branch"]
    if any(type(n) is not int or n < 0 for n in (p.branch, state["updates"])):
        raise ValueError("invalid training counter")
    # 先清空内存中的容器，再逐条填回存档里的树。正常续训会恢复原来的 n 和 w。
    p.tree.clear()
    p.legacy.clear()
    for exp, key, dirs, n, w, *extra in state["tree"]:
        directions = tuple(map(tuple, dirs))
        size = (len(directions),)
        # 读档时检查长度、有限性和取值范围。每份访问最多贡献 ±1 的回报。
        visits, returns = _array(n, size), _array(w, size)
        if (visits < 0).any() or (np.abs(returns) > visits + 1e-8).any():
            raise ValueError("invalid PUCT statistics")
        context = tuple(extra[0]) if extra else ()
        if extra and (
            context[:1] != (1,)
            or len(context) not in (1, p.d + 1)
            or any(type(i) is not int or abs(i) > 2 for i in context)
        ):
            raise ValueError("invalid paired context")
        summary = SparseChain(
            (p.c.c_window,) * p.d, tuple((tuple(i), v) for i, v in key), context
        )
        if p.c.paired_feedback and not context:
            # 原有候选表随训练轮换。以方向向量对齐相同旧节点，保留原始树供校验。
            pooled = p.legacy.setdefault((tuple(exp), summary), {})
            for direction, count, value in zip(directions, visits, returns):
                a, b = pooled.get(direction, (0.0, 0.0))
                pooled[direction] = (a + count, b + value)
        # 仍检查旧方向是否会映到重复的输出槽。先验由当前 C 在选方向时重新计算。
        # A saved bounded chart may have saturated axes below max_exp. Its
        # ordered direction table records the available axes of that episode.
        output_heads(np.asarray(directions), np.any(np.asarray(directions) > 0, axis=0))
        p.tree[tuple(exp), summary, directions] = PUCT(
            torch.from_numpy(visits), torch.from_numpy(returns), restored=True
        )
    if len(p.tree) != len(state["tree"]):
        raise ValueError("duplicate PUCT context")
    return state["updates"]


def _save(path, state):
    # 先写同目录临时文件，完成同步后再替换，故障时保留上一个完整分支。
    raw = _encode(state)
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        with temp.open("wb") as stream:
            stream.write(gzip.compress(raw, compresslevel=3, mtime=0))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def _exclusive(path):
    # 同一个训练流只允许一个写入者。进程退出后操作系统自动释放锁。
    with path.open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"cannot lock training stream {path}") from exc
        yield


def _summary(state):
    return dict(
        branches=state["branch"],
        c_updates=state["updates"],
        contexts=len(state["tree"]),
        visits=sum(float(np.sum(t[3])) for t in state["tree"]),
        returns=sum(float(np.sum(t[4])) for t in state["tree"]),
        successful_directions=len(state["successful"]),
        c_sha256=_digest([state["weights"], state.get("locations"), state.get("seed")]),
        tree_sha256=_digest(state["tree"]),
        state_sha256=_digest(state),
    )


@contextmanager
def training_session(p, path, *, initialize=False, source=None):
    """先加锁再恢复。同名工作存档优先，初次可从指定只读快照导入。"""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    identity = _identity(p)
    if source is not None and Path(source).resolve() == path.resolve():
        raise ValueError("the read-only source must differ from the working path")
    with _exclusive(path.with_suffix(".lock")):
        # 已有工作文件优先，否则首次从只读快照导入。后面的 commit 只会写 path。
        origin = path if path.exists() or source is None else Path(source)
        loaded = origin.is_file()
        if not loaded and (source is not None or not initialize):
            raise FileNotFoundError(f"training checkpoint required: {origin}")
        updates = 0
        if loaded:
            with gzip.open(origin, "rb") as stream:
                state = json.load(stream)
            updates = _restore(p, state, identity)
            # 恢复后立即重新导出并比对摘要，检查权重、树和计数能否无损恢复。
            if _digest(_snapshot(p, identity, updates)) != _digest(state):
                raise ValueError(f"training checkpoint failed round-trip check: {path}")
        else:
            state = _snapshot(p, identity, 0)
        before = _summary(state)
        info = dict(checkpoint=path.name, loaded=loaded, before=before, after=before)

        def commit():
            # 每结算一个窗口 branch 加 1。这里防止一个窗口重复保存或多个窗口漏存。
            if p.branch != info["after"]["branches"] + 1:
                raise RuntimeError("expected one newly settled branch")
            current = _snapshot(p, identity, updates)
            _save(path, current)
            info["after"] = _summary(current)

        # 控制权交回 run_episode 的 with 代码块。commit 会同步更新返回日志中的 after。
        yield info, commit
