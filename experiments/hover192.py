"""Frozen R191 controller and diagnostic interventions. No changes to the planner."""

import argparse
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments import hover184 as runner
from experiments.hover181_warm import preload
from experiments.hover191 import BLEND
from namp import search
from namp.mapped import MappedField
from namp.puct import PUCT
from namp.training import _save

ROOT = Path(__file__).resolve().parents[1] / "portability192"
CASES = range(192201, 192265)
ARMS = ("full", "fine", "split", "prior", "rotate", "second")
ALL = (*ARMS, "fixed", "center")
MODE = "main"
CONFIRM = range(192301, 192365)
CHECK = ("fixed", "full", "split")


class CenterField(MappedField):
    """Allow cross-scale sharing at identical physical centers only."""

    def _store(self, c, w, item):
        super()._store(c, (1,) * len(w), item)


class SplitField(MappedField):
    """Keep normal writes and reads, but put the fine level in its own field."""

    def __init__(self, *args):
        super().__init__(*args)
        self.coarse = MappedField(*args)

    def view(self, exp):
        return self.coarse.view(exp) if any(exp) else super().view(exp)

    def start_queries(self):
        super().start_queries()
        self.coarse.start_queries()

    def release_queries(self):
        super().release_queries()
        if hasattr(self, "coarse"):
            self.coarse.release_queries()

    def finish_action(self, **kwargs):
        return super().finish_action(**kwargs) + self.coarse.finish_action(**kwargs)


def rotate(credit, directions, offset):
    """Permute axis identity within the same exponent increment where possible."""
    vector = credit.direction
    if np.count_nonzero(vector) != 1:
        return credit
    eligible = np.flatnonzero(
        (np.count_nonzero(directions, axis=1) == 1) & (directions.max(axis=1) == vector.max())
    )
    if len(eligible) < 2:
        return credit
    i = np.flatnonzero((directions[eligible] == vector).all(axis=1))[0]
    j = eligible[(i + 1 + offset % (len(eligible) - 1)) % len(eligible)]
    target = torch.zeros_like(credit.target)
    target[j] = 1
    return replace(credit, direction=directions[j], target=target, reference=None)


def run(c, arm, *, trace=False):
    assert arm in ALL
    choose, rank, describe = search.choose_direction, PUCT.rank, runner.describe
    cfg = runner.CFG if arm != "fine" else replace(runner.CFG, max_scales=1)
    # This shift is fixed within a case and independent of its realized return.
    offset = int(np.random.default_rng(900000 + c).integers(11))
    ranks = []
    changes = []

    def measure_rank(node, prior, budget, exploration=0.0):
        assert exploration == 0
        scores, order = rank(node, prior, budget, exploration)
        ranks.append((node, prior, order))
        if arm == "prior":
            return torch.zeros_like(scores), prior.argsort(descending=True, stable=True)[
                :budget
            ]
        return scores, order

    def decide(p, graph, chain):
        credit = choose(p, graph, chain)
        if credit is None:
            return None
        new = credit
        if arm == "fixed":
            # The modal complete path from R191. Keep computing the original search.
            directions = p.increment.slots[tuple(graph.exp)][0]
            vector = np.eye(12, dtype=int)[5]
            j = np.flatnonzero((directions == vector).all(axis=1))[0]
            if not np.array_equal(credit.direction, vector):
                target = torch.zeros_like(credit.target)
                target[j] = 1
                new = replace(credit, direction=vector, target=target, reference=None)
        elif arm == "rotate":
            new = rotate(credit, p.increment.slots[tuple(graph.exp)][0], offset)
        elif arm == "second" and credit.reference is not None:
            new = credit.alternative()
        changes.append(new is not credit)
        return new

    def collect(p, decision):
        # The R184 harness has stopped both clocks before this function.
        extra = describe(p, decision)
        assert len(ranks) == len(changes) == len(decision.credits)
        extra["audit"] = dict(
            visits=sum(int(n.visits.sum().item() > 0) for n, _, _ in ranks),
            history_changes=sum(int(order[0] != pr.argmax()) for _, pr, order in ranks),
            redirected=sum(changes),
            legacy=p.metrics["legacy_prior_hits"],
            q=[float(v) for _, v in decision.candidates[: len(p.actions)]],
            control=decision.verification["blend"],
        )
        ranks.clear()
        changes.clear()
        return extra

    with (
        patch.object(runner, "CFG", cfg),
        patch.object(runner, "describe", collect),
        patch.object(PUCT, "rank", measure_rank),
        patch.object(search, "choose_direction", decide),
        patch(
            "namp.mapped.MappedField",
            {"split": SplitField, "center": CenterField}.get(arm, MappedField),
        ),
    ):
        if trace:
            return runner.run(c, "off_weighted", "audit", engine="direct", control=BLEND)
        data = runner.run(c, "off_weighted", MODE, engine="direct", control=BLEND)
    data.update(arm=arm, offset=offset)
    return data


def job(spec):
    folder, c, arm = spec
    path = folder / f"{c}_{arm}.json.gz"
    if path.exists():
        return
    z = run(c, arm)
    _save(path, z)
    print(c, arm, len(z["records"]), z["records"][-1]["stop"], flush=True)


def specs(folder, cases, arms=ARMS):
    for c in cases:
        order = arms[:: 1 if c % 2 else -1]
        k = ((c - CASES.start) // 2) % len(order)
        for arm in order[k:] + order[:k]:
            yield folder, c, arm


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--cases", type=int, nargs="+", default=CASES)
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--extra", choices=("fixed", "center"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    preload()
    with get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        runs = (
            ((args.folder, c, args.extra) for c in args.cases)
            if args.extra
            else specs(args.folder, args.cases)
        )
        if args.confirm:
            runs = specs(args.folder, CONFIRM, CHECK)
        list(pool.imap_unordered(job, runs))
