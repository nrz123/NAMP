"""Offline flight replay at the observed vertical exits. Never fed back to planning."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.flight209 import save_table
from experiments.flight213 import ARMS, GROUPS, ROOT
from experiments.hover180 import read
from scenarios.flight203 import Flight


def replay(e, episode, ahead):
    log = episode["log"]
    side = 1 if log[-1]["state"][2] > 0 else -1
    # Preserve the identical state, disturbances, attitude commands and horizon.
    # This intervention uses the future failure direction and is diagnostic only.
    start = len(log) - ahead
    assert start >= 0
    e.steps = start
    e.s = (
        np.asarray(log[start - 1]["state"], dtype=float).copy()
        if start
        else e.initial_state.copy()
    )
    for step in log[start:]:
        control = np.asarray(step["action"], dtype=float).copy()
        control[0] = -side
        e.step(control)
        terminal = e.event(e.s)
        if terminal:
            return terminal
    return 0


def inspect(episode):
    log = episode["log"]
    if abs(log[-1]["state"][2]) < 1:
        return None
    seed, task = episode["seed"], episode["task"]
    e = Flight(seed, task)
    e.initial_state = e.s.copy()
    for step in log:
        assert np.allclose(e.step(step["action"]), step["state"], atol=1e-10, rtol=0)
    assert e.event(e.s) == -1
    n = len(log)
    assert n >= 3
    pen = log[-2]
    current = log[-3]["state"]
    row = dict(
        arm=episode["arm"],
        seed=seed,
        task=task,
        steps=n,
        exit_z=e.s[2],
        z_before_two=current[2],
        vz_before_two=current[8],
        thrust_before_two=pen["action"][0],
        source=pen["selected_source"],
        best_rep=max(pen["post"]),
        contacted=int(pen["fine"] or pen["coarse"]),
        previous_coarse_positive=int(
            any(s["parts"][-1][3] > 1e-10 and s["executed_score"] > 1e-10 for s in log[:-2])
        ),
    )
    for ahead in (1, 2, 3):
        row[f"outcome_{ahead}"] = replay(e, episode, ahead)
    return row


def run(root):
    records = []
    for arm in ARMS:
        z = []
        for group in GROUPS:
            path = root / "records" / f"trials_{group}_{arm}.json.gz"
            for episode in read(path):
                row = inspect(episode)
                if row is not None:
                    z.append(row)
        records.extend(z)
        print(arm, len(z), [sum(r[f"outcome_{n}"] >= 0 for r in z) for n in (1, 2, 3)])
    save_table(root / "height.csv", records)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", nargs="?", type=Path, default=ROOT)
    run(ap.parse_args().folder)
