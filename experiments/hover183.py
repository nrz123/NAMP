"""R183 matched hover trials. Diagnostics and candidate serialization run outside the timer."""

import argparse
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

from experiments import hover181 as trial
from experiments.hover181_warm import preload
from experiments.hover182 import LIMITS, meter
from namp.incremental import IncrementalPlanner
from namp.planner import Planner
from namp.training import _digest, _save

ROOT = Path(__file__).resolve().parents[1] / "portability183"
CASES = range(183101, 183165)
AUDIT = range(183201, 183209)
METHODS = {"original": Planner, "incremental": IncrementalPlanner}
COUNTS = (
    "graph_patches",
    "index_rows_retained",
    "incoming_relinked",
    "projected_rows_reused",
    "prefix_nodes_reused",
    "products_reused",
)


def run(c, method, mode):
    limit = LIMITS.get(mode)
    extra = []
    with (
        patch.object(trial, "Planner", METHODS[method]),
        patch.object(trial, "LIMIT", limit),
        meter() as audit,
    ):
        decide = trial.decide

        def collect(e, p, *args):
            before = p.metrics.copy()
            result = decide(e, p, *args)
            d = result[1]
            row = {}
            if result[3] is None:
                row = dict(
                    candidates=d.candidates,
                    passes=_digest(d.passes),
                    verification=_digest(d.verification),
                    savings={k: p.metrics[k] - before[k] for k in COUNTS},
                )
            extra.append(row)
            return result

        with patch.object(trial, "decide", collect):
            data = trial.run(c, "auto", "cpu" if limit else "calls")
    data.update(method=method, mode=mode, limit=limit)
    for r, w, obs in zip(data["records"], audit, extra, strict=True):
        r.update(obs, work=w)
    return data


def job(spec):
    folder, c, method, mode = spec
    path = folder / f"{c}_{mode}_{method}.json.gz"
    if path.exists():
        return
    if mode == "audit":
        from benchmarks.hover183_replay import audit

        z = audit(c, method)
    else:
        z = run(c, method, mode)
    _save(path, z)
    records = z["records"]
    print(
        c,
        mode,
        method,
        len(records),
        records[-1]["stop"] or ("exit" if records[-1]["reward"] < 0 else "ok"),
        flush=True,
    )


def specs(folder, cases, modes):
    for mode in modes:
        for c in cases or (AUDIT if mode == "audit" else CASES):
            order = list(METHODS)
            if ((c - 1) // 2 + int(mode == "long")) % 2:
                order.reverse()
            for method in order:
                yield folder, c, method, mode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cases", nargs="+", type=int)
    parser.add_argument(
        "--modes", nargs="+", choices=[*LIMITS, "audit"], default=["long", "main", "audit"]
    )
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(job, specs(args.folder, args.cases, args.modes)))
