"""独立重跑基线、扩张配置及同状态分支。计时和内存只做记录。"""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.arrival_audit import run as baseline
from experiments.resource178 import ARCHIVE, ARMS, NEW, base, run
from experiments.resource178_common import probe
from namp.training import _digest, _save


def strip(data):
    return {
        **{k: v for k, v in data.items() if k not in ("logs", "rss_kib")},
        "logs": [
            {k: v for k, v in r.items() if k not in ("wall", "cpu")} for r in data["logs"]
        ],
    }


def specs():
    return (
        [(g, c, "A12") for c in NEW[::8] for g in "ab"]
        + [("a", NEW.start, a) for a in ARMS[1:]]
        + [("b", NEW.start, "common")]
    )


def rerun(spec):
    folder, g, c, a = spec
    path = folder / f"{g}_{c}_{a}.json.gz"
    if path.exists():
        return
    if a == "A12":
        d = baseline(g, c, "C")
        assert not d["stopped"]
        z = {k: d[k] for k in ("case", "stream", "steps", "source", "calls")}
    elif a == "common":
        z = probe(g, c)
    else:
        z = strip(run(g, c, a))
    _save(path, z)
    print(g, c, a, flush=True)


def check(data, folder, g, c):
    for group, case, arm in specs():
        if group != g or case != c:
            continue
        z = base.read(folder / f"{g}_{c}_{arm}.json.gz")
        if arm == "common":
            expected = data["common"]
        else:
            r = strip(data["runs"][ARMS.index(arm)])
            expected = (
                {k: r[k] for k in ("case", "stream", "steps", "source", "calls")}
                if arm == "A12"
                else r
            )
        assert _digest(expected) == _digest(z), (g, c, arm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(rerun, [(args.folder, *s) for s in specs()]))
    if args.check:
        for g, c in sorted({(g, c) for g, c, a in specs()}):
            check(base.read(ARCHIVE / f"{g}_{c}.json.gz"), args.folder, g, c)
        print("replays", len(specs()))
