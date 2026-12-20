"""独立重跑未挂载 R166 观察器的原控制器。"""

import argparse
from multiprocessing import get_context
from pathlib import Path

from experiments.horizon_audit import ARCHIVE, NEW, read
from experiments.reliable import evaluate
from experiments.return_trace import PRIOR
from namp.training import _digest


def check(spec):
    stream, case, expected = spec
    plain = evaluate(PRIOR, "buffer", stream, "r32", case)
    assert _digest(plain) == expected, (stream, case)
    print(stream, case, len(plain["steps"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=ARCHIVE)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    specs = []
    for path in sorted(args.folder.glob("batch_*.json.gz")):
        for data in read(path):
            m = data["main"]
            if m["case"] in NEW:
                specs.append((m["stream"], m["case"], _digest(m)))
    assert len(specs) == 64 and {(g, c) for g, c, _ in specs} == {
        (g, c) for c in NEW for g in "ab"
    }
    with get_context("spawn").Pool(args.workers) as pool:
        list(pool.imap_unordered(check, specs))
