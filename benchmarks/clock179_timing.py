"""只在 A 已经访问的状态上对齐事后可行性，独立于闭环控制。"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from experiments.clock179 import ARCHIVE
from scenarios.shocks import Buffer

from .flight_trials import verify_csv
from .horizon_paths import advance
from .reverse_audit import viable


def recover(rows, env):
    tape = tuple(map(int, env.noise))
    safe = viable(tape)
    s = tuple(map(int, env.s))
    seq = []
    for t, r in enumerate(rows, 1):
        assert t == int(r["step"]) and not env.event(s)
        a, b = int(r["cmd"]), int(r["reference"])
        choices = safe.get(s, ())
        seq.append(
            dict(
                case=int(r["case"]),
                stream=r["stream"],
                step=t,
                x=s[0],
                y=s[1],
                cmd=a,
                reference=b,
                cap=int(r["cap"]),
                used=int(r["used"]),
                hit=int(r["hit"]),
                control_hit=int(r["control_hit"]),
                possible=int(bool(choices)),
                lost=int(bool(choices) and a not in choices),
                recovered=int(bool(choices) and a not in choices and b in choices),
                harmed=int(a in choices and b not in choices),
            )
        )
        s = advance(s, a, tape[t - 1])
    assert len(rows) == env.limit or env.event(s)
    assert sum(r["lost"] for r in seq) <= 1
    return seq


def audit(folder, pack):
    def read(name):
        with (folder / f"{name}.csv").open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    groups = defaultdict(list)
    for r in read("matched"):
        if r["scope"] == "baseline":
            groups[int(r["case"]), r["stream"]].append(r)
    actual = {
        (int(r["case"]), r["stream"], int(r["step"])): r
        for r in read("trajectory")
        if r["arm"] == "A"
    }
    details = []
    for (c, g), rows in sorted(groups.items()):
        for r in recover(rows, Buffer(c)):
            w = actual[c, g, r["step"]]
            assert all(int(w[k]) == r[k] for k in ("cmd", "hit", "lost"))
            assert int(w["viable"]) == r["possible"]
            details.append(r)
    assert len(details) == len(actual)
    result = []
    for left, right in [(1, 6), (7, 10), (11, 16), (17, 24), (1, 24)]:
        window = [r for r in details if left <= r["step"] <= right]
        result.append(
            dict(
                window=f"{left}-{right}",
                n=len(window),
                **{
                    k: sum(r[k] for r in window)
                    for k in ("possible", "lost", "recovered", "harmed")
                },
                **{
                    k: mean(r[k] for r in window) for k in ("cap", "used", "hit", "control_hit")
                },
            )
        )
    verify_csv(folder, "timing", result, pack)
    verify_csv(folder, "timing_steps", details, pack)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVE)
    parser.add_argument("--pack", action="store_true")
    audit(**vars(parser.parse_args()))
