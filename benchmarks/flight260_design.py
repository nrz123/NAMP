"""Reconstruct physical states, layouts, shocks and the historical exclusions."""

import argparse
import hashlib
from importlib import import_module
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight246_summary import starts
from benchmarks.flight260 import BATCHES, design, scopes


def digest(*values):
    return hashlib.sha256(b"".join(v.tobytes() for v in values)).hexdigest()


def check(out):
    manifest = []
    states = set()
    ids = set()
    out.mkdir(exist_ok=True, parents=True)
    for batch in BATCHES:
        groups = {s: k for k, seeds in scopes(batch) for s in seeds}
        assert len(groups) == 240 and ids.isdisjoint(groups)
        ids.update(groups)
        seen = {}
        for name, cls, s, t, order in design(batch):
            env = cls(s, t)
            assert env.limit == 16
            key = s, t
            state = env.s.tobytes()
            assert seen.setdefault(key, state) == state
            manifest.append(
                dict(
                    batch=batch,
                    scope=groups[s],
                    scene=name,
                    seed=s,
                    task=t,
                    stream="a" if s % 2 else "b",
                    order="/".join(order),
                    initial=digest(env.s),
                    layout=digest(env.goal, env.centers),
                    wind=digest(env.wind),
                )
            )
        assert len(set(seen.values())) == len(seen) == 480
        assert states.isdisjoint(seen.values())
        states.update(seen.values())
    assert len(states) == 1440 and len(manifest) == 2880 and len(ids) == 720
    assert len({(r["scene"], r["seed"], r["task"]) for r in manifest}) == 2880
    write(out / "design.csv", manifest)
    checks = []
    for past in [*range(250, 260), "252_shift"]:
        module = import_module(f"benchmarks.flight{past}")
        prior = starts(module.cases)
        seeds = {s for i in range(8) for _, _, s, _, _ in module.cases(i)}
        overlap = states & prior
        checks.append(
            dict(
                source=past,
                seeds=len(seeds),
                starts=len(prior),
                new_starts=len(states),
                seed_overlap=len(ids & seeds),
                state_overlap=len(overlap),
            )
        )
        print(checks[-1], flush=True)
        assert not overlap and ids.isdisjoint(seeds)
    write(out / "independence.csv", checks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    check(ap.parse_args().out)
