"""R145 补充闭环审计。记录局部任务第一次失去可行后续的控制步。"""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.flight_trials import verify_csv
from benchmarks.inertia import check_run, training
from benchmarks.inertia_exact import solve, values
from experiments.inertia import ARCHIVE, CASES, H, environment, group, read
from namp.training import _save


def trajectory(r):
    env = environment(r["case"])
    rows = []
    for j, s in enumerate(r["steps"]):
        remaining = H - j
        q, _ = values(env, remaining, "bound")
        chosen, _ = solve(env, s["action"], remaining, "bound")
        if rows:
            # 前一首动作之后按代表动作最优执行，等于现在最优值再折扣一步。
            assert abs(rows[-1]["chosen"] - env.gamma * max(q)) < 1e-12
        estimate = np.array([v for _, v in s["candidates"][: len(q)]])
        rows.append(
            dict(
                case=r["case"],
                arm=r["arm"],
                group=group(r["case"]),
                step=j + 1,
                remaining=remaining,
                optimal=max(q),
                chosen=chosen,
                loss=int(max(q) > 0 and chosen <= 0),
                recovery=int(max(q) <= 0 and chosen > 0),
                mae=float(np.mean(abs(q - estimate))),
                calls=s["calls"],
            )
        )
        env.step(s["action"])
    return rows


def audit(folder, pack=False):
    source = training(folder)[-1]["state_sha256"]
    original = read(folder / "large.json.gz")
    batches = {a: read(folder / f"{a}.json.gz") for a in ("full", "single")}
    batches["large"] = (
        [read(folder / f"follow_{c}.json.gz") for c in CASES]
        if pack
        else read(folder / "follow.json.gz")
    )
    steps, results = [], []
    for arm, batch in batches.items():
        assert [r["case"] for r in batch] == list(CASES)
        for i, r in enumerate(batch):
            assert r["arm"] == arm
            check_run(r, source, extended=True)
            if arm == "large":
                assert r["steps"][0] == original[i]["steps"][0]
            series = trajectory(r)
            steps.extend(series)
            loss = next((s["step"] for s in series if s["loss"]), None)
            outcome = r["outcome"]
            viable = int(series[0]["optimal"] > 0)
            recovery = sum(s["recovery"] for s in series)
            if viable and outcome != "goal":
                assert loss is not None
            if outcome == "goal" and (loss is not None or not viable):
                assert recovery
            results.append(
                dict(
                    case=r["case"],
                    group=group(r["case"]),
                    arm=arm,
                    viable=viable,
                    first_loss=loss,
                    recovery=recovery,
                    outcome=outcome,
                    steps=len(series),
                    calls=sum(s["calls"] for s in series),
                )
            )
        rows = [x for x in results if x["arm"] == arm]
        print(
            arm,
            "goals",
            sum(x["outcome"] == "goal" for x in rows),
            "loss at 1-6",
            [sum(x["first_loss"] == i for x in rows) for i in range(1, H + 1)],
            "recoveries",
            sum(x["recovery"] for x in rows),
        )
    verify_csv(folder, "steps", steps, pack)
    verify_csv(folder, "closed", results, pack)
    if pack:
        _save(folder / "follow.json.gz", batches["large"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)
