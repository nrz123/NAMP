"""Resimulate only starts where removing the backup bonus would change a decision.

This is conditional attribution, not an independent set of tasks. Retain all
physics calls and all other R245 checks. Only the value used for the vote changes.
"""

import argparse
from functools import partial
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight238 import courses
from benchmarks.flight238_summary import trials
from benchmarks.flight240 import main, run
from benchmarks.flight240_summary import read
from benchmarks.flight241_effects import read as table
from benchmarks.flight242 import flight
from benchmarks.flight242_summary import same_history
from benchmarks.flight245 import COLUMNS
from benchmarks.flight245_summary import audit_episode, without_credit
from experiments.flight245 import make
from namp.recovery_review import RecoveryReview


class NoCredit(RecoveryReview):
    def choose_local(self, p, trials, scores, log):
        original = super().choose_local(p, trials, scores, log)
        return without_credit(log) if log["recovery"]["reviews"] else original


def factory(seed, env, arm, cls):
    p = make(seed, env, arm, cls)
    p.updates_factory = NoCredit
    return p


def changed(folder):
    data = trials((folder / "traces").glob("*_R245.csv"), COLUMNS)
    for (scene, seed, task, arm), seq in sorted(data.items()):
        for i, r in enumerate(seq):
            local = read(r).get("local", {})
            if not local.get("recovery", {}).get("reviews"):
                continue
            raw = without_credit(local)
            if (-1 if raw is None else raw) != local["accepted"]:
                yield (scene, seed, task, arm), i, seq
                break


def design(shard, folder):
    scenes = dict(courses())
    for (scene, seed, task, arm), i, seq in changed(folder):
        if (seed - 1) % 8 == shard:
            yield scene, scenes[scene], seed, task, (arm,)


def audit(folder, dest, out):
    scenes = dict(courses())
    groups = trials(dest.glob("*.csv"), COLUMNS)
    states = {
        (r["scene"], int(r["seed"]), r["task"]): r["outcome"]
        for r in table(folder, "episodes")
        if r["arm"] == "R245"
    }
    rows = []
    for key, i, seq in changed(folder):
        scene, seed, task, arm = key
        counter = groups.pop(key)
        for a, b in zip(seq[:i], counter[:i], strict=True):
            same_history(a, b)
        assert not counter[i]["cut"]
        before = read(counter[i])["local"]
        after = read(seq[i])["local"]
        assert (
            before["recovery"] == after["recovery"] and before["accepted"] != after["accepted"]
        )
        z = audit_episode(key[:3], scenes[scene], arm, counter, [], ignore_credit=True)
        a, b = z["outcome"], states[key[:3]]
        rows.append(
            dict(
                scene=scene,
                seed=seed,
                task=task,
                step=i + 1,
                no_credit=before["accepted"],
                credit=after["accepted"],
                changed_control=int(seq[i]["action"] != counter[i]["action"]),
                without=a,
                with_credit=b,
                delta=int(b == "success") - int(a == "success"),
                calls=z["calls"],
                cpu=z["cpu"],
            )
        )
    assert not groups
    out.mkdir(exist_ok=True, parents=True)
    write(out / "credit.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--parity", type=int, choices=(0, 1))
    ap.add_argument("--review", type=Path)
    args = ap.parse_args()
    if args.review:
        audit(args.folder, args.dest, args.review)
    elif args.root and args.parity is not None:
        runner = partial(
            run,
            design=partial(design, folder=args.folder),
            rollout=partial(flight, factory=factory),
        )
        main(args.root, args.dest, args.parity, None, runner=runner)
    else:
        ap.error("pass --review or both --root and --parity")
