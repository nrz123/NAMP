"""Attribute shared physical samples to faces of the *observed* R224 graph."""

import argparse
import csv
import gc
import sys
from collections import Counter
from pathlib import Path

from benchmarks.flight224 import restore
from benchmarks.flight225 import controller, decision
from experiments.hover181_warm import preload
from namp.interface import InterfaceUpdates
from scenarios.flight203 import TASKS


class Trace(InterfaceUpdates):
    def __init__(self):
        super().__init__()
        self.spent = Counter()
        self.required = set()
        self.weak = 0

    def probe(self, planner, cell):
        if cell in self.probes:
            return self.probes[cell]
        before = planner.boundary.env.calls
        result = super().probe(planner, cell)
        self.spent[cell] = planner.boundary.env.calls - before
        return result

    def _sample(self, planner, point, exp):
        key = point, exp
        if key not in self.draws:
            view = planner.regions.view(exp)
            if view.anchor(point) is None:
                self.draws[key] = list(planner.window.faces(point, exp, view))
        rows = super()._sample(planner, point, exp)
        for axis, _, _, cells in self.draws.get(key, ()):
            if exp[axis]:
                self.weak += 1
            else:
                self.required.update(cells)
        return rows


def main(root):
    preload()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "seed",
            "task",
            "calls",
            "faces",
            "weaker_faces",
            "face_calls",
            "shared_or_required",
            "exclusive",
            "cut",
        )
    )
    for start in (224101, 224102):
        base = restore(root, start)
        gc.collect()
        for seed in (start, start + 1000, start + 1002):
            for task in TASKS:
                p = controller(seed, task, base, "R224")
                audit = Trace()
                p.updates_factory = lambda: audit
                row = decision(p, "R224")
                if not row["cut"]:
                    assert sum(audit.spent.values()) == row["face_calls"]
                keep = sum(audit.spent[k] for k in audit.required)
                writer.writerow(
                    (
                        seed,
                        task,
                        row["calls"],
                        row.get("tested"),
                        audit.weak,
                        row["face_calls"],
                        keep,
                        row["face_calls"] - keep,
                        row["cut"],
                    )
                )
                sys.stdout.flush()
        del base, p
        gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    main(ap.parse_args().root)
