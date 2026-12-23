"""Replay R214's seven lost near successes with only the stopped value changed.

This is a selected regression set, not a held-out estimate of success rates.
No training or checkpoint writes. Each archive supplies its own reference trajectory.
"""

import csv
import gc
from unittest.mock import patch

import numpy as np

from experiments import flight214_run as runner
from experiments.flight214 import BANKS, ROOT, load, make
from experiments.hover180 import read


def revised(*args):
    p = make(*args)
    assert p.stopped_value is None and p.filter_self_loops and p.rerank_blend
    p.stopped_value = -1.0
    return p


def check_stream(group, seeds):
    ref = {
        e["seed"]: e
        for e in read(ROOT / "records" / f"trials_{group}_r214.json.gz")
        if e["task"] == "near"
    }
    BANKS["r214"] = load(ROOT / "r214" / group, "r214")
    for seed in seeds:
        gc.collect()
        original = ref[seed]
        # Verify the original decisions on the same host before the paired run.
        control = runner.flight(seed, "near", "r214")
        for key in ("env", "checkpoint", "event"):
            assert original[key] == control[key]
        for x, y in zip(original["log"], control["log"], strict=True):
            for key in ("action", "state", "post", "calls"):
                np.testing.assert_array_equal(x[key], y[key])
        with patch.object(runner, "make", revised):
            result = runner.flight(seed, "near", "r214")
        assert result["env"] == control["env"]
        assert result["checkpoint"] == control["checkpoint"]
        # The state is shared only up to the first different action.
        first_score = first_action = None
        for step, (x, y) in enumerate(zip(control["log"], result["log"]), 1):
            if first_score is None and not np.array_equal(x["post"], y["post"]):
                first_score = step
            if x["action"] != y["action"]:
                first_action = step
                break
        print(seed, control["event"], result["event"], first_score, first_action, flush=True)


def main():
    with (ROOT / "near.csv").open() as f:
        lost = [r for r in csv.DictReader(f) if r["control"] == "1" and r["r214"] != "1"]
    assert len(lost) == 7
    runner.preload()
    print("seed previous_event new_event first_score_change first_action_change")
    enabled = gc.isenabled()
    gc.disable()
    try:
        for group in ("a", "b"):
            check_stream(group, [int(r["seed"]) for r in lost if r["group"] == group])
            BANKS.clear()
            gc.collect()
    finally:
        BANKS.clear()
        if enabled:
            gc.enable()


if __name__ == "__main__":
    main()
