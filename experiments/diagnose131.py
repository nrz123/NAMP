"""独立确定性短视对照与首次损失诊断。仅在正式训练完成之后读取实验结果。"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from scenarios.run import ARMS, GROUPS

from .feasibility import feasible


def short_only(env):
    """无网络、无价值表。依次检查原始代表动作，找到可延续两步的第一个动作。"""
    for k in range(env.limit):
        safe_now = []
        for a in env.actions:
            y = env.predict(env.s, a)
            if env.event(y) < 0:
                continue
            safe_now.append(a)
            if k == env.limit - 1 or any(
                env.event(env.predict(y, b)) >= 0 for b in env.actions
            ):
                break
        else:
            a = safe_now[0] if safe_now else env.actions[0]
        if env.event(env.step(a)):
            break
    return int(env.event(env.s) == 0), env.calls - env.steps, env.steps


def first_loss(row, env):
    """给定首次错误动作，离线计算它最早不能再坚持到第几步，含该动作。"""
    state = env.s
    n = env.limit
    if not feasible(env, state, n):
        return None
    for w in row["windows"]:
        for d in w["steps"]:
            n -= 1
            if not feasible(env, d["state"], n):
                h = next(h for h in range(n + 1) if not feasible(env, d["state"], h))
                alternatives = [
                    a[0] for a, q in d["candidates"]
                    if feasible(env, env.transition(state, a), n)
                ]
                log = d.get("verification", {})
                return dict(step=env.limit - n, horizon=1 + h, action=d["action"][0],
                            original_unknown=log.get("unknown"),
                            checked=bool(log.get("checks")), alternatives=alternatives)
            state = d["state"]
    return None


def main(folder):
    short_rows, losses = [], []
    for arm in ARMS:
        for f in sorted((folder / arm).glob("*/*/*.json")):
            row = json.loads(f.read_bytes())
            g, case = row["group"], row["case"]
            task = GROUPS[g][0]
            item = first_loss(row, task(case))
            if item:
                losses.append(dict(arm=arm, group=g, case=case, **item))
            if arm == "baseline":
                ok, calls, steps = short_only(task(case))
                short_rows.append(dict(group=g, case=case, success=ok, calls=calls, steps=steps))
    if len(short_rows) != 60:
        raise ValueError("missing cases")
    for name, rows in (("short_only", short_rows), ("losses", losses)):
        with (folder / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for group in GROUPS:
        subset = [r for r in short_rows if r["group"] == group]
        print(group, {k: sum(r[k] for r in subset) for k in ("success", "calls", "steps")})
    for arm in ARMS:
        print(arm, Counter((r["group"], r["horizon"]) for r in losses if r["arm"] == arm))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
