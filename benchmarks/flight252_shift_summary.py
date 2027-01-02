"""Reconstruct the held-out shift study, including matched wind and gate geometry."""

import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmarks import flight251, flight252
from benchmarks.flight234_summary import write
from benchmarks.flight237_replay import check_pair
from benchmarks.flight238_summary import trials
from benchmarks.flight242_summary import compare
from benchmarks.flight246_summary import starts
from benchmarks.flight250_effects import estimate
from benchmarks.flight250_summary import save_traces
from benchmarks.flight252_audit import episode
from benchmarks.flight252_shift import ARMS, OPENING, RHO, STRATA, cases, designs
from benchmarks.flight252_summary import profile, resources, totals
from experiments.flight203 import Limited


def verify(job):
    key, seq = job
    name, s, t = key
    course = dict(designs())
    cls = course[name]
    if name.endswith("-1"):
        check_pair(cls, course[name[:-2] + "+1"], s, t)
    env, plain = cls(s, t), Limited(s, t)
    np.testing.assert_array_equal(env.s, plain.s)
    np.testing.assert_array_equal(env.goal, plain.goal)
    rho = RHO[name[:-2]]
    np.testing.assert_array_equal(env.wind[0], 3 * plain.wind[0])
    np.testing.assert_allclose(
        env.wind[1:] - rho * env.wind[:-1],
        3 * np.sqrt(1 - rho * rho) * plain.wind[1:],
        rtol=0,
        atol=1.0e-14,
    )
    d, lo, hi = OPENING
    axis = env.goal[:2] / np.linalg.norm(env.goal[:2])
    np.testing.assert_allclose(env.centers @ axis, d, atol=1.0e-12)
    cross = env.centers @ np.array([-axis[1], axis[0]]) * int(name[-2:])
    np.testing.assert_allclose(
        [cross[0] + env.post_radius, cross[10] - env.post_radius], [lo, hi], atol=1.0e-12
    )
    rows = {a: episode(key, cls, a, seq[a]) for a in ARMS}
    pairs = [compare(key, a, "R252", seq, rows) for a in ARMS if a != "R252"]
    return list(rows.values()), pairs


def audit(source, out, workers):
    out.mkdir(exist_ok=True, parents=True)
    data = trials(source.glob("*.csv"), flight252.COLUMNS)
    keys = sorted((name, s, t) for i in range(8) for name, _, s, t, _ in cases(i))
    assert len(set(keys)) == len(keys) == 384
    assert set(data) == {(*k, a) for k in keys for a in ARMS}
    jobs = [(k, {a: data[(*k, a)] for a in ARMS}) for k in keys]
    with get_context("fork").Pool(workers) as pool:
        results = pool.map(verify, jobs, chunksize=4)
    now = starts(cases)
    assert len(now) == 192 and now.isdisjoint(starts(flight252.cases) | starts(flight251.cases))
    episodes = [r for rows, _ in results for r in rows]
    pairs = [r for _, rows in results for r in rows]
    summary, contrasts, limits = [], [], []
    for name, strata in [(n, ((n, ids),)) for n, ids in STRATA] + [("combined", STRATA)]:
        seeds = {s for _, ids in strata for s in ids}
        for a in ARMS:
            records = [r for r in episodes if r["seed"] in seeds and r["arm"] == a]
            summary.append(totals(name, a, records))
            limits.extend(profile(name, a, records))
            if a != "R252":
                diff = [r for r in pairs if r["seed"] in seeds and r["reference"] == a]
                contrasts.append(dict(scope=name, **estimate(diff, strata)))
    for label, rows in (
        ("summary", summary),
        ("contrasts", contrasts),
        ("pairs", pairs),
        ("episodes", episodes),
        ("limits", limits),
        ("resources", list(resources("combined", STRATA, episodes, arms=ARMS))),
    ):
        write(out / (label + ".csv"), rows)
    save_traces(data, out, scopes=STRATA)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    audit(args.source, args.output, args.workers)
