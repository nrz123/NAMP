"""Diagnostic only. At the first rank change, try each Q winner for one action."""

import argparse
import csv
import gc
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight230 import REPORT, evaluate
from benchmarks.flight235 import EXTRA
from benchmarks.flight236 import COLUMNS as PRIOR
from benchmarks.flight236 import DIAGNOSTICS
from benchmarks.flight237 import TASKS, designs
from benchmarks.flight238 import SEEDS
from benchmarks.flight238_holdout import Exact
from experiments.flight238 import fast
from experiments.hover181_warm import preload

ARMS = ("raw_full", "raw_local")
COLUMNS = [*PRIOR, "pivot"]


def cases(paths):
    data = defaultdict(list)
    for path in paths:
        with path.open(newline="") as fp:
            for r in csv.DictReader(fp):
                if r["arm"] == "optimized" and not r["scene"].startswith("gust"):
                    data[r["scene"], int(r["seed"]), r["task"]].append(r)
    for scene, cls in designs():
        for seed in SEEDS:
            for task in TASKS:
                seq = sorted(data[scene, seed, task], key=lambda r: int(r["step"]))
                assert seq and (
                    seq[-1]["cut"] or seq[-1]["event"] in ("1", "-1") or seq[-1]["step"] == "16"
                )
                for i, row in enumerate(seq):
                    if row["comparison"]:
                        c = json.loads(row["comparison"])
                        if c["full_rank"] != c["local_rank"]:
                            yield scene, cls, seed, task, seq[:i], c
                            break


class Fork(Exact):
    def _choose_action(self, graph, step, passes, credits):
        d = super()._choose_action(graph, step, passes, credits)
        if step != self.pivot:
            return d
        roots = self.target["roots"]
        assert [list(a) for a, _ in d.candidates] == roots
        assert [q for _, q in d.candidates] == self.target["full_q"]
        assert list(d.action) == roots[self.target["full_index"]]
        # No stored suffix, policy or clearance belongs to a forced action.
        # Planner.plan will compute its own expected successor before execute.
        a = d.candidates[self.target[self.which]][0]
        self.forced = True
        return replace(d, action=a, verification={"continuation": {}})


def run(root, parity, paths):
    tasks = list(cases(paths))
    preload()
    base = restore(root, 226101 + parity)
    gc.collect()
    for scene, cls, seed, task, prefix, c in tasks:
        if (seed - SEEDS.start) % 2 != parity:
            continue
        for arm in ARMS if (seed // 2) % 2 else ARMS[::-1]:
            env = cls(seed, task)
            p = fast(seed, env, Fork)
            p.pivot, p.target, p.which = len(prefix), c, arm[4:] + "_rank"
            p.forced = False
            for r in evaluate(p, base, arm, REPORT + tuple(EXTRA + DIAGNOSTICS)):
                i = r["step"] - 1
                if not r["cut"]:
                    r["action"] = " ".join(str(float(x)) for x in p.executed)
                    if i < p.pivot:
                        assert r["action"] == prefix[i]["action"]
                    else:
                        assert p.forced
                r["post_hit"] = int(not r["cut"] and env.clearance(env.s) <= 0)
                yield dict(scene=scene, pivot=p.pivot + 1, **r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("paths", type=Path, nargs="+")
    ap.add_argument("--parity", type=int, choices=(0, 1), required=True)
    args = ap.parse_args()
    out = csv.DictWriter(
        sys.stdout, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n"
    )
    out.writeheader()
    for row in run(args.root, args.parity, args.paths):
        out.writerow(row)
        if row["cut"] or row["event"] or row["step"] == 16:
            sys.stdout.flush()
