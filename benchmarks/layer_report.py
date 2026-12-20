"""将逐决策审计压缩成可核对的误差、排序表，并诊断新样本中仍错排的动作。"""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.diverse import search
from benchmarks.flight_trials import verify_csv
from benchmarks.horizon_lp import feasible
from benchmarks.layers import measures
from experiments.calibrated import ARCHIVE, OLD
from experiments.diverse import read


def errors(records):
    for h in range(5):
        cases = [r for r in records if h < len(r["finite"])]
        diff = np.array(
            [np.subtract(r["finite"][h]["grid"], r["finite"][h]["ref"]) for r in cases]
        )

        def best(key):
            return [int(np.argmax(r["finite"][h][key])) for r in cases]

        ref, grid = best("ref"), best("grid")
        yield dict(
            horizon=h + 1,
            n=len(cases),
            bias=diff.mean(),
            mae=abs(diff).mean(),
            matched=sum(i == j for i, j in zip(ref, grid)),
            physical=sum(r["labels"][i] for r, i in zip(cases, ref)),
            grid=sum(r["labels"][i] for r, i in zip(cases, grid)),
        )


def transitions(group, records):
    previous = None
    for stage in (
        "sample",
        "cost",
        "begin",
        "inherit",
        "one",
        "last_begin",
        "last_inherit",
        "end",
        "scores",
        "corrected",
    ):
        top = np.array([r[stage] for r in records])
        yield dict(
            group=group,
            stage=stage,
            n=len(records),
            viable=int(top.sum()),
            lost=None if previous is None else int((previous > top).sum()),
            gained=None if previous is None else int((previous < top).sum()),
        )
        previous = top


def missed(probes, logs):
    """仅离线诊断。若第一步后已无全程安全解，查最早无法继续安全的时域。"""
    for p, r in zip(probes, logs, strict=True):
        if not p["mixed"] or p["corrected_all"]:
            continue
        t, c, k = r["task"], r["case"], r["step"]
        env = OLD[t][0](c)
        for previous in logs:
            if (previous["task"], previous["case"]) == (t, c) and previous["step"] < k:
                env.step([previous["actual"]])
        assert env.steps == k - 1
        for u, viable, q in zip(r["actions"], r["labels"], r["corrected"], strict=True):
            target = env.predict(env.s, [u])
            left = env.limit - env.steps
            forced = next(
                (j for j in range(1, left + 1) if not feasible(env, target, j - 1)), None
            )
            assert viable == int(forced is None)
            base = env.event(target) or env.waypoint_reward(target)
            values = {}
            for h in range(1, min(6, left) + 1):
                tail = (
                    env.gamma * search(env, target, h - 1)[0]
                    if h > 1 and not env.event(target)
                    else 0
                )
                values[f"h{h}"] = env.gamma * (base + tail)
            yield dict(
                task=t,
                case=c,
                step=k,
                action=u,
                viable=viable,
                forced=forced,
                score=q,
                **values,
            )


def audit(folder, pack):
    records = read(folder / "layers.json.gz")
    fresh = read(folder / "early.json.gz")
    old = list(measures(records))
    probes = list(measures(fresh))
    verify_csv(folder, "probes", old + probes, False)
    verify_csv(folder, "errors", list(errors(records)), pack)
    ranks = [
        *transitions("critical", old),
        *transitions("early", [r for r in probes if r["mixed"]]),
    ]
    verify_csv(folder, "ranks", ranks, pack)
    verify_csv(folder, "missed", list(missed(probes, fresh)), pack)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.pack)
