"""One matched training-only replay. Keep visit supervision distinct from return ranking."""

import gc
from dataclasses import replace

from benchmarks.flight221_run import BANKS, load
from experiments.flight223 import ARMS, ROOT
from experiments.flight223_continue import extension, learn
from experiments.flight_training import _run_jobs
from experiments.hover180 import read
from experiments.hover181_warm import preload


def replay(group, root=ROOT):
    """Intersect settled windows before looking at their returns or any evaluation data."""
    sets = []
    for arm in ARMS:
        data = read(root / "extended" / arm / group / "training.json.gz")
        sets.append({(e["seed"], e["task"]) for e in data["episodes"] if e["window"]["pairs"]})
    return sorted(set.intersection(*sets))


def visit_episode(base, p, updates):
    p.success_visits = True
    return learn(base, p, updates)


feedback = replace(
    extension,
    episode=visit_episode,
    flags=lambda a: dict(**extension.flags(a), success_visits=True, visit_weight=0.1),
)
feedback.tasks = replay


def resume(arm, group):
    feedback.banks[group] = BANKS[group, arm]
    feedback.worker(ROOT / "followup", arm, group)


if __name__ == "__main__":
    gc.disable()
    preload()
    for g in "ab":
        if not replay(g):
            raise ValueError(f"No matched windows in {g}")
        load(ROOT, g, "extended", study=extension)
        gc.collect()
    _run_jobs(resume, [(a, g) for g in "ab" for a in ARMS], 4)
