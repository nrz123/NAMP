"""Fix each tested first disturbance and stress both continuations on fresh suffixes."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.flight234_summary import write
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight240_summary import action, read
from benchmarks.flight244_local import DRAWS, follow
from benchmarks.flight245 import COLUMNS, SEEDS
from benchmarks.flight245_local import Switched
from namp.timed_review import corrections
from scenarios.flight245 import RecoveryFlight


def paired(a, b):
    return dict(
        original=int((a == 1).sum()),
        switched=int((b == 1).sum()),
        rescued=int(((a != 1) & (b == 1)).sum()),
        lost=int(((a == 1) & (b != 1)).sum()),
    )


def test_routes(data):
    scenes = dict(courses())
    for (scene, seed, task, arm), seq in sorted(data.items()):
        if arm != "R245" or not any("recovery" in read(r).get("local", {}) for r in seq):
            continue
        env = scenes[scene](seed, task)
        env.call_budget = 8000
        g = RecoveryFlight(env)
        expected = None
        for i, r in enumerate(seq):
            if r["cut"]:
                break
            env.begin()
            g.observe(env.s, expected)
            local = read(r).get("local", {})
            rec = local.get("recovery", {})
            if rec.get("reviews"):
                left = env.limit - i
                locked = g.sequence(env.s, left)
                opts = list(corrections(left))
                alternatives = list(corrections(left - 1))
                offset = (
                    810000000
                    + (
                        (seed - SEEDS.start) * 16
                        + list(scenes).index(scene) * 2
                        + int(task == "still")
                    )
                    * 256
                    + i * DRAWS
                )
                actual = env.wind[i:].copy()
                draws = np.zeros((DRAWS, left, 3))
                try:
                    for m in range(DRAWS):
                        env.resample_future(offset + m)
                        draws[m] = env.wind[i:]
                finally:
                    env.wind[i:] = actual
                for item in rec["reviews"]:
                    j = item["j"]
                    for sign, b, e, h, _ in item["backups"]:
                        draws[:, 0] = locked[sign, 0]
                        y, _ = follow(env, g, opts[j], draws)
                        other = Switched(opts[j], alternatives[b])
                        z, _ = follow(env, g, other, draws)
                        yield dict(
                            scene=scene,
                            seed=seed,
                            task=task,
                            step=i + 1,
                            scope="primary" if seed in SEEDS else "replication",
                            option=j,
                            used=int(local["accepted"] == j),
                            sign=sign,
                            backup=b,
                            predicted=int(e == 1 and h >= 0.12),
                            offset=offset,
                            draws=DRAWS,
                            **paired(y, z),
                        )
            u = action(r)
            expected = env.predict(env.s, u)
            env.step(u)


def run(folder, dest):
    rows = list(test_routes(trials(folder.glob("*.csv"), COLUMNS)))
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "backups.csv", rows)
    groups = defaultdict(Counter)
    for r in rows:
        for scope in (r["scope"], "all"):
            for mode in ("all", "chosen") if r["used"] else ("all",):
                totals = groups[scope, mode, r["predicted"]]
                totals["n"] += 1
                totals.update(
                    {k: r[k] for k in ("draws", "original", "switched", "rescued", "lost")}
                )
    write(
        dest / "switches.csv",
        [dict(scope=s, mode=m, predicted=p, **v) for (s, m, p), v in sorted(groups.items())],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    run(args.folder, args.dest)
