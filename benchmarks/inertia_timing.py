"""独立串行测量首步 CPU 时间。NAMP 已在计时前建好 Planner 并完成读档。"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np

from benchmarks.inertia_exact import values
from experiments.inertia import ARCHIVE, CASES, FULL, TRAIN, H, environment, read
from namp.planner import Planner
from namp.training import training_session


def measure(case, source, step):
    env = environment(case)
    p = Planner(env, FULL)
    with TemporaryDirectory() as tmp, training_session(p, Path(tmp) / "eval.gz", source=source):
        p.branch += 1
        start = process_time()
        d = p.plan()
        elapsed = process_time() - start
        assert env.calls == step["calls"]
        np.testing.assert_array_equal(d.action, step["action"])
        np.testing.assert_allclose(
            [x[1] for x in d.candidates], [x[1] for x in step["candidates"]], rtol=0, atol=1e-12
        )
    out = dict(case=case, full=elapsed)
    for method in ("all", "bound", "beam"):
        cap = step["calls"] if method == "beam" else None
        start = process_time()
        values(env, H, method, cap)
        out[method] = process_time() - start
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--folder", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    folder = args.folder
    source = folder / str(TRAIN[-1]) / "learner.json.gz"
    if (folder / "full.json.gz").is_file():
        episodes = read(folder / "full.json.gz")
    else:
        episodes = [read(folder / f"full_{i}.json.gz") for i in CASES]
    assert [r["case"] for r in episodes] == list(CASES)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("case", "full", "all", "bound", "beam"), lineterminator="\n"
        )
        writer.writeheader()
        for r in episodes:
            writer.writerow(measure(r["case"], source, r["steps"][0]))
            stream.flush()
