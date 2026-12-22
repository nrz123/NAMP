"""One-command interventions, continuing with the same full planner and wind."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight197_run import flags
from experiments.flight200_pairs import alternative, intervention
from experiments.flight200_run import plan
from experiments.flight203_pairs import single
from experiments.flight207 import ROOT, TEST
from experiments.flight207_run import MODES, clean, job, planner, prepare
from experiments.flight207_shadow import copies
from experiments.hover180 import read
from namp.training import _save
from scenarios.flight203 import TASKS


def stratum(full, fine):
    main, probe = flags(full), flags(fine)
    if probe["fine"]:
        return "hit"
    if main["fine"]:
        return "internal"
    return "coarse" if main["moved"] else "neither"


def record(p, ref, prev_hit):
    """Probe before backup. Only the full post-backup planner is used for continuations."""
    f = flags(ref)
    opts = {"fine": single(p), "off": intervention(p, "off")}
    if f["coarse"]:
        opts["zero"] = intervention(p, "zero")
    group = stratum(ref, opts["fine"][0])
    d, r = plan(p)
    for k in r:
        if k != "cpu":
            np.testing.assert_equal(r[k], ref[k])
    branches = {}
    table = {}
    for name, (x, successor) in opts.items():
        a = tuple(x["action"])
        # Fine-only serves as a timing probe everywhere. Compare its actual command
        # at every independent coarse contact and at first entry into reachability.
        compare = name != "fine" or group == "coarse" or (group == "hit" and not prev_hit)
        if compare and a != d.action and a not in table:
            table[a] = name
            branches[name] = alternative(p, a, successor)
        x["branch_key"] = (table[a] if a != d.action else "full") if compare else None
    p.execute(d)
    assert np.array_equal(p.boundary.env.s, ref["state"])
    return dict(
        group=group,
        probes={k: x for k, (x, _) in opts.items()},
        branches=branches,
        cost=[r["calls"], r["cpu"]],
    )


@copies()
def audit(root, episode):
    p, digest = planner(root, episode["seed"], episode["task"], episode["arm"])
    assert digest == episode["checkpoint"]
    seen = False
    rows = []
    for i, ref in enumerate(episode["log"]):
        if not i % 4:
            clean()
        row = record(p, ref, seen)
        seen |= row["group"] == "hit"
        rows.append(row)
    return rows


def task(spec):
    folder, root, c, t = spec
    path = folder / f"{c}_{t}_pairs.json.gz"
    if path.exists():
        return
    for a in np.roll(MODES, (c + list(TASKS).index(t)) % len(MODES)).tolist():
        job((folder, root, c, t, a))
    episode = read(folder / f"{c}_{t}_full.json.gz")
    rows = audit(root, episode)
    _save(path, rows)
    print(
        c,
        t,
        "pairs",
        len(rows),
        sum(len(r["branches"]) for r in rows),
        sum(r["group"] == "coarse" for r in rows),
        flush=True,
    )


def run(folder, root, workers):
    folder.mkdir(exist_ok=True, parents=True)
    prepare(root, MODES)
    jobs = [(folder, root, c, t) for c in TEST for t in TASKS]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        list(pool.map(task, jobs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    run(a.folder, a.root, a.workers)
