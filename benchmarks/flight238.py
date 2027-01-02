"""New mirrored starts for causal decisions and bit-for-bit engine comparisons."""

import argparse
import csv
import gc
import hashlib
import json
import sys
from itertools import permutations
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight230 import REPORT, evaluate
from benchmarks.flight235 import EXTRA, TimedCheck
from benchmarks.flight236 import COLUMNS as PRIOR
from benchmarks.flight236 import DIAGNOSTICS
from benchmarks.flight237 import TASKS, designs
from experiments.flight238 import ARMS, make
from experiments.hover181_warm import preload

SEEDS = range(251101, 251117)
TIMES = ("build_ns", "backup_ns", "shadow_ns")
COLUMNS = [*PRIOR, *TIMES, "fingerprint", "comparison"]
ORDERS = tuple(permutations(ARMS))


class Gust:
    def resample_future(self, seed):
        super().resample_future(seed)
        self.wind[self.steps :] *= 3.0


def courses():
    for scene, cls in designs():
        yield scene, cls
        if scene.startswith("slot"):
            yield "gust" + scene[-2:], type("GustSlot", (Gust, cls), {})


class Capture(TimedCheck):
    def plan(self, **kwargs):
        self.comparison = None
        if self.memory.field is not None:
            self.regions.clock.clear()
        d = super().plan(**kwargs)
        self.executed = d.action
        return d


def text(x):
    return json.dumps(x, separators=(",", ":"), allow_nan=False)


def encode(c):
    if not c:
        return "", ""
    # Retain exact ordered control values and scores. The digest includes
    # every reviewed path and its safety information, not just its root.
    full = text(c)
    digest = hashlib.sha256(full.encode()).hexdigest()
    compact = dict(
        c,
        trials=[
            (i, s, h, len(path), side, hit, failed, gap)
            for i, s, h, path, side, hit, failed, gap in c["trials"]
        ],
    )
    return digest, text(compact)


def flight(base, scene, cls, seed, task, arm):
    env = cls(seed, task)
    p = make(seed, env, arm, Capture)
    for row in evaluate(p, base, arm, REPORT + tuple(EXTRA + DIAGNOSTICS)):
        if not row["cut"]:
            row["action"] = " ".join(str(float(x)) for x in p.executed)
            if p.comparison:
                c = p.comparison
                assert (
                    tuple(p.executed)
                    == c["roots"][c["local_index" if p.use_local else "full_index"]]
                )
            assert bool(p.comparison) == bool(row["full"])
        row["post_hit"] = int(not row["cut"] and env.clearance(env.s) <= 0)
        row.update({k: p.regions.clock[k] for k in TIMES})
        row["fingerprint"], row["comparison"] = encode(None if row["cut"] else p.comparison)
        yield dict(scene=scene, **row)


def run(root, shard):
    preload()
    base = restore(root, 226101 + shard % 2)
    gc.collect()
    for i, (scene, cls) in enumerate(courses()):
        for seed in SEEDS[shard::4]:
            for j, task in enumerate(TASKS):
                for arm in ORDERS[(i * 2 + seed - SEEDS.start + j) % len(ORDERS)]:
                    yield from flight(base, scene, cls, seed, task, arm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--shard", type=int, choices=range(4), required=True)
    args = ap.parse_args()
    out = csv.DictWriter(
        sys.stdout, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n"
    )
    out.writeheader()
    for row in run(args.root, args.shard):
        out.writerow(row)
        if row["cut"] or row["event"] or row["step"] == 16:
            sys.stdout.flush()
