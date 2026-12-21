"""Count actual calls on the same initial decisions. Exclude these from budget timings."""

import argparse
import csv
from pathlib import Path
from time import process_time

from experiments.hover181_warm import preload
from experiments.hover185_profile import TRACK, profile
from experiments.hover186 import ENGINES, ROOT
from namp.training import _digest

TRACKED = TRACK | {
    ("attention.py", "__post_init__"),
    ("attention.py", "adaptive_input"),
    ("attention.py", "prior"),
    ("matrix.py", "patch"),
    ("matrix.py", "_pack"),
    ("matrix.py", "plan_select"),
    ("reuse.py", "plan_select"),
    ("reuse.py", "patch"),
    ("reuse.py", "patch_buffers"),
    ("reuse.py", "inputs"),
    ("hover180.py", "predict_many"),
    ("dynamics.py", "transition_batch"),
}


def main(folder):
    preload()
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    for arm in ("off_root", "on_all"):
        ref = None
        for engine in ENGINES:
            rows, signature = profile(
                engine,
                track=TRACKED,
                cases=(186201, 186202, 186203),
                arm=arm,
                cpu_clock=process_time,
            )
            if ref is None:
                ref = signature
            assert len(signature) == len(ref) == 15
            assert _digest([r[0] for r in ref]) == _digest([r[0] for r in signature])
            matches = sum(_digest(a) == _digest(b) for a, b in zip(ref, signature, strict=True))
            print(arm, engine, "matched action and Q", matches, flush=True)
            records.extend((arm, *r) for r in rows)
    with (folder / "profile.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "fit",
                "engine",
                "module",
                "function",
                "calls",
                "self_seconds",
                "inclusive_seconds",
            ]
        )
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    main(parser.parse_args().folder)
