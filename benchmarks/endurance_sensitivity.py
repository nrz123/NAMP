"""R162 事后敏感性分析。按任务或测试种子整体剔除，拆分过程奖励和终止惩罚。"""

import argparse
from itertools import product
from math import fsum, isclose
from pathlib import Path
from shutil import copyfile
from statistics import mean
from tempfile import TemporaryDirectory

from experiments.diverse import read
from experiments.endurance import ARCHIVE, GROUPS, TASKS, TEST, initial, source
from experiments.reliable import evaluate
from namp.training import _digest

from .flight_trials import verify_csv
from .reliable_data import verify_main


def decompose(log):
    env = TASKS[log["task"]][0](log["case"])
    total = verify_main(env, log["steps"], log)
    event = env.event(env.s)
    terminal = event * env.gamma**env.steps
    return total, int(not event), terminal


def first(a, b, key):
    return next((i for i, (x, y) in enumerate(zip(a, b), 1) if x[key] != y[key]), 0)


def pairs(data):
    for c in TEST:
        for t, g in GROUPS:
            a, b = (data[t, g, c, k] for k in ("initial", "r32"))
            old, safe0, pen0 = decompose(a)
            new, safe1, pen1 = decompose(b)
            yield dict(
                task=t,
                stream=g,
                case=c,
                before=old,
                after=new,
                safe_before=safe0,
                safe_after=safe1,
                return_delta=new - old,
                success_delta=safe1 - safe0,
                terminal_delta=pen1 - pen0,
                process_delta=(new - pen1) - (old - pen0),
                first_path=first(a["steps"], b["steps"], "paths"),
                first_action=first(a["steps"], b["steps"], "action"),
            )


def leave_one_out(rows):
    for key, labels in [("task", TASKS), ("case", TEST)]:
        for label in labels:
            group = [r for r in rows if r[key] != label]
            yield dict(
                excluded=key,
                value=label,
                n=len(group),
                return_delta=mean(r["return_delta"] for r in group),
                success_delta=mean(r["success_delta"] for r in group),
            )


def contributions(rows):
    for a, b in product([0, 1], repeat=2):
        group = [r for r in rows if (r["safe_before"], r["safe_after"]) == (a, b)]
        yield dict(
            before=a,
            after=b,
            n=len(group),
            contribution=fsum(r["return_delta"] for r in group) / len(rows),
        )


def replan_first(folder, data):
    """单独重算固定首个测试种子的 24 条全程轨迹。"""
    for t, g in GROUPS:
        for phase in ("initial", "r32"):
            # evaluate 需要 phase/g/t/learner.json.gz。初始模型来自 R161。
            with TemporaryDirectory() as tmp:
                target = source(Path(tmp), t, g, phase)
                target.parent.mkdir(parents=True)
                parent = initial(t, g) if phase == "initial" else source(folder, t, g, phase)
                copyfile(parent, target)
                log = evaluate(Path(tmp), t, g, phase, TEST.start)
                assert _digest(log) == _digest(data[t, g, TEST.start, phase])
                print("replanned", t, g, phase, flush=True)


def audit(folder, write=False, replan=False):
    data = {
        (r["task"], r["stream"], r["case"], r["phase"]): r
        for r in read(folder / "test.json.gz")
    }
    rows = list(pairs(data))
    groups = list(contributions(rows))
    assert len(rows) == len(TEST) * len(GROUPS) == sum(r["n"] for r in groups)
    assert isclose(
        sum(r["contribution"] for r in groups),
        mean(r["return_delta"] for r in rows),
        abs_tol=1e-14,
    )
    for name, batch in [
        ("decomposition", rows),
        ("outcomes", groups),
        ("leave_one_out", list(leave_one_out(rows))),
    ]:
        verify_csv(folder, name, batch, write)
        print(name, len(batch))
    if replan:
        replan_first(folder, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--replan", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.write, args.replan)
