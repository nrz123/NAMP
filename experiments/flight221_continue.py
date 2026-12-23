"""Matched continuations from the previous stage, always isolated by arm and stream."""

import argparse
import gc

from benchmarks.flight221_run import BANKS, load
from experiments.flight221 import ARMS, ROOT, study
from experiments.flight_training import _run_jobs
from experiments.hover181_warm import preload

# Probe offsets of the next eight branches are 2,3,4,5,6,7,0,1.
EXTRA = {
    "a": [
        (220013, "farther"),
        (221019, "forward"),
        (220009, "cross"),
        (221027, "farther"),
        (221013, "farther"),
        (220011, "reverse"),
        (221003, "middle"),
        (220015, "near"),
    ],
    "b": [
        (220026, "farther"),
        (221016, "middle"),
        (220012, "farther"),
        (220010, "reverse"),
        (220016, "middle"),
        (220008, "cross"),
        (221026, "farther"),
        (220026, "forward"),
    ],
}


# Align natural probe rotations with active coarse decisions in training data.
# All three arms share these schedules, including any budget interruptions.
POST = {
    "a": [(221027, "farther"), (220011, "reverse"), (220009, "cross"), (221027, "forward")],
    "b": [(220008, "cross"), (221026, "farther"), (220026, "forward"), (220010, "reverse")],
}


# First four seeds per stream with first-pass fine span >= 4 on 'forward'
# in [221401,222001). No outcome or held-out data used for the screen.
SEEDS = {"a": [221409, 221441, 221457, 221489], "b": [221440, 221448, 221576, 221832]}


SCHEDULES = {
    "extended": EXTRA,
    "followup": POST,
    "fresh": {
        g: [(s, t) for t in ("middle", "forward") for s in seeds] for g, seeds in SEEDS.items()
    },
}
PREVIOUS = {"extended": "training", "followup": "extended", "fresh": "followup"}
WORKERS = {"extended": 6, "followup": 3, "fresh": 5}


def resume(stage, arm, group):
    study.banks[group] = BANKS[group, arm]
    study.tasks = SCHEDULES[stage].__getitem__
    study.worker(ROOT / stage, arm, group)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=SCHEDULES.keys())
    stage = ap.parse_args().stage
    gc.disable()
    preload()
    for g in "ab":
        load(ROOT, g, PREVIOUS[stage])
        gc.collect()
    _run_jobs(resume, [(stage, a, g) for g in "ab" for a in ARMS], WORKERS[stage])
