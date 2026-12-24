"""R223 matched additional windows. Use the first comparable decision in each segment."""

import gc
from dataclasses import replace

from benchmarks.flight221_run import BANKS, load
from experiments.flight217 import episode
from experiments.flight223 import ARMS, ROOT, flags, study
from experiments.flight_training import _run_jobs
from experiments.hover181_warm import preload


def tasks(group):
    # New seeds only. The same two forward starts in both arms and both streams.
    first = 223401 + "ab".index(group)
    return [(first + 2 * i, ("near", "middle")[i % 2]) for i in range(16)]


def learn(base, p, updates):
    p.first_comparable = True
    return episode(base, p, updates)


extension = replace(
    study, episode=learn, flags=lambda a: dict(**flags(a), first_comparable=True)
)
extension.tasks = tasks


def resume(arm, group):
    extension.banks[group] = BANKS[group, arm]
    extension.worker(ROOT / "extended", arm, group)


if __name__ == "__main__":
    gc.disable()
    preload()
    for g in "ab":
        load(ROOT, g, study=study)
        gc.collect()
    _run_jobs(resume, [(arm, g) for g in "ab" for arm in ARMS], 4)
