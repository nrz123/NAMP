"""独立重算两个配对测试种子，排除计时和细层参照的学习来源标识。"""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.hover180 import ARCHIVE, read, snapshot
from experiments.hover180_control import control
from experiments.hover180_more import stable
from experiments.hover180_run import run
from namp.training import _digest


def clean(r):
    r["steps"] = list(map(stable, r["steps"]))
    if r.get("abort"):
        r["abort"] = stable(r["abort"])
    if r["arm"] == "fine":
        del r["source"]
    return _digest(r)


def check(spec):
    raw, c, arm = spec
    ref = read(raw / f"{c}_{arm}.json.gz") if raw else read(ARCHIVE / f"{c}.json.gz")[arm]
    if arm in ("cem", "zero"):
        got = control(c, arm)
    elif arm == "fine":
        got = run(c, arm, snapshot("b"))
    else:
        got = run(c, arm)
    assert clean(ref) == clean(got), (c, arm)
    print(c, arm, "ok", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    with get_context("fork").Pool(5) as pool:
        pool.map(
            check,
            [
                (args.raw, c, a)
                for c in (180101, 180117)
                for a in ("a", "b", "fine", "cem", "zero")
            ],
        )
