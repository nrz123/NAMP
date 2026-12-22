"""Independent bounded continuous feedback. No planner calls or future wind."""

import numpy as np

from scenarios.flight203 import TASKS, Flight

TEST = range(203201, 203265)
TRAIN = {"a": range(203001, 203071, 2), "b": range(203002, 203072, 2)}


def feedback(e):
    s = e.s
    t = max(0.55, 1.95 - 0.15 * e.steps)
    a = 2 * (e.goal[:2] - s[:2] - s[6:8] * t) / t**2
    a /= max(1.0, np.linalg.norm(a) / 4.4)
    tilt = 0.7 * np.linalg.norm(s[3:5]) + 0.3 * np.arctan(np.linalg.norm(a) / 9.81)
    thrust = (9.81 - 5 * s[2] - 3 * s[8]) / np.cos(tilt)
    return np.clip([(thrust - 9.81) / 4, -a[1] / 4.905, a[0] / 4.905, 0.0], -1.0, 1.0)


def witness(c, task, discrete=False):
    e = Flight(c, task)
    path = []
    error = np.zeros(4)
    while not e.event(e.s) and e.steps < e.limit:
        u = feedback(e)
        if discrete:
            target = u + error
            index = np.argmin(np.sum(np.square(e.actions - target), axis=1))
            u = np.asarray(e.actions[index])
            error = target - u
        path.append((u, e.step(u)))
    return dict(seed=c, task=task, path=path, event=e.event(e.s))


def training_tasks(g):
    return [(c, tuple(TASKS)[(i + (g == "b")) % len(TASKS)]) for i, c in enumerate(TRAIN[g])]


if __name__ == "__main__":
    for task in TASKS:
        cases = [witness(c, task) for c in TEST]
        discrete = [witness(c, task, True) for c in TEST]
        print(
            task,
            sum(d["event"] == 1 for d in cases),
            max(len(d["path"]) for d in cases),
            sum(d["event"] == 1 for d in discrete),
        )
    print(
        "training",
        sum(witness(c, t)["event"] == 1 for g in TRAIN for c, t in training_tasks(g)),
    )
