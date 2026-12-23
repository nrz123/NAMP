"""Frozen four-way closed-loop tests and isolated first-action interventions."""

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.flight197_run import measure
from experiments.flight207_shadow import PrivateNodes
from experiments.flight209 import GROUPS
from experiments.flight216 import ARMS, ROOT, TEST, make, study
from experiments.flight_evaluation import evaluate_flight
from experiments.flight_training import CAP, LIMIT, Frozen
from experiments.hover180 import read
from experiments.hover181 import stream
from experiments.hover181_warm import preload
from namp.training import _save
from scenarios.flight203 import TASKS, Flight

# Fixed in advance. All seven starts for four seeds in each learning stream.
PROBE = range(TEST.start, TEST.start + 8)


class Audit(Frozen):
    """Observe the actual pre-backup root policy, including any continuous proposal."""

    def _build_levels(self, previous, credits, alternative_level):
        levels, path, rescan = super()._build_levels(previous, credits, alternative_level)
        g = levels[0]
        if previous is None:
            self.trace_rows.append([])
        i = g.root
        actions = g.rows[i]
        j = int(g.plan_select()[i])
        weights = [0.0] * len(actions)
        if not g.dead(i):
            if self.soft_policy:
                weights = g.weights[i, : len(actions)].tolist()
            else:
                weights[j] = 1.0
        # The last three iterations may deliberately pin a root action.
        free = g.root_choice is None
        scores = g.scores(i)[: len(actions)] + g.bonus[i, : len(actions)]
        live = [k for k, row in enumerate(actions) if not row.stopped]
        if live and free:
            assert j == max(live, key=scores.__getitem__)
        self.trace_rows[-1].append(
            dict(
                weights=weights,
                scores=scores.tolist(),
                free=free,
                live=live,
                extra=actions[-1].action if len(actions) > len(self.actions) else None,
                nodes=g.n,
                error=max(c["mass_error"] for c in self.chain_cache.values()),
            )
        )
        return levels, path, rescan


def planner(seed, task, arm):
    p = make(seed, task, arm, Audit)
    p.trace_rows = []
    p.audit_channels = True
    return p


def flight(seed, task, arm):
    p = planner(seed, task, arm)
    data = evaluate_flight(p, seed, task, arm, study, geometry=True, actions=True)
    for s, rounds in zip(data["log"], p.trace_rows, strict=True):
        assert len(rounds) == len(s["contacts"])
        s["policy"] = rounds
    return data


def controls(entry):
    return [*Flight.actions, *([entry["extra"]] if entry["extra"] is not None else [])]


def mode(entry):
    if not entry["live"]:
        return None
    return tuple(controls(entry)[int(np.argmax(entry["weights"]))])


def intervention(data, action):
    """Replace only the first physical command. Re-plan normally from step two."""
    seed, task, arm = data["seed"], data["task"], data["arm"]
    base, info = study.banks[arm]
    assert data["checkpoint"] == info["state_sha256"]
    p = planner(seed, task, arm)
    p.C.restore_weights(base.C.checkpoint_weights())
    p.tree = PrivateNodes(base.tree)
    p.legacy = base.legacy
    p.successful_directions = [a.copy() for a in base.successful_directions]
    p.branch = base.branch + 1
    e = p.boundary.env
    log = []
    while e.steps < e.limit and not e.event(e.s):
        d, r = measure(p, "post")
        assert 0 < r["calls"] <= CAP and 0 < r["cpu"] <= LIMIT
        if not e.steps:
            first = data["log"][0]
            assert list(d.action) == first["action"] and r["calls"] == first["calls"]
            assert [v["weights"] for v in p.trace_rows[0]] == [
                v["weights"] for v in first["policy"]
            ]
            assert action in p.root_predictions
            p._decision_ticket = d = replace(d, action=action)
        p.execute(d)
        log.append([d.action, e.s.tolist(), r["calls"], r["cpu"]])
    return dict(event=e.event(e.s), log=log)


def probes(data):
    first = data["log"][0]
    actions = [mode(first["policy"][i]) for i in (0, 2)]
    results = {}
    for i, a in enumerate(actions):
        if a is None:
            continue
        if a == tuple(first["action"]):
            results[str(i)] = dict(event=data["event"], source="main")
        elif i and actions[0] == a:
            results["1"] = dict(event=results["0"]["event"], source="same")
        else:
            results[str(i)] = dict(**intervention(data, a), source="rerun")
    return results


def trial(job):
    root, seed, task, arm, probe = job
    folder = root / ("probes" if probe else "trials") / arm
    name = f"{seed}_{task}"
    dest = folder / (name + ".json.gz")
    if dest.exists():
        assert read(dest)["checkpoint"] == study.banks[arm][1]["state_sha256"]
        return True
    gc.collect()
    try:
        if probe:
            original = read(root / "trials" / arm / dest.name)
            data = dict(
                seed=seed,
                task=task,
                arm=arm,
                checkpoint=original["checkpoint"],
                results=probes(original),
            )
        else:
            data = flight(seed, task, arm)
    except RuntimeError as err:
        info = err.args[0]
        if not (isinstance(info, tuple) and len(info) == 4 and info[-1] in ("cpu", "calls")):
            raise
        assert info[-1] == "cpu"
        with (folder / (name + ".cutoff")).open("a") as out:
            print(info[1], file=out)
        print("cutoff", probe, arm, seed, task, info[1], flush=True)
        return False
    _save(dest, data)
    print("probe" if probe else "trial", arm, seed, task, data.get("event"), flush=True)
    return True


def evaluate(root, group, arms, workers, seeds, probe=False):
    for arm in arms:
        (root / ("probes" if probe else "trials") / arm).mkdir(parents=True, exist_ok=True)
    jobs = []
    for c in seeds:
        if stream(c) != group:
            continue
        for i, t in enumerate(TASKS):
            k = (c // 2 + i) % len(arms)
            jobs.extend((root, c, t, a, probe) for a in arms[k:] + arms[:k])
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for _ in range(3):
            done = list(pool.map(trial, jobs))
            jobs = [j for j, ok in zip(jobs, done, strict=True) if not ok]
            if not jobs:
                break
    for job in jobs:
        if not any(trial(job) for _ in range(4)):
            raise RuntimeError(("repeated cutoff", job))
    print("complete", root.name, group, arms, probe, flush=True)


def run(root, group, arms, workers, include_probes=True):
    gc.disable()
    try:
        for arm in arms:
            study.banks[arm] = study.load(root / arm / group, arm)
            print("loaded", group, arm, flush=True)
        gc.collect()
        gc.freeze()
        evaluate(root, group, arms, workers, TEST)
        if include_probes:
            evaluate(root, group, arms, workers, PROBE, probe=True)
        if "greedy" in arms:
            # Secondary comparison with identical actively trained weights and visits.
            # Greedy flights already used these same banks.
            others = ARMS[1:]
            study.banks.update(dict.fromkeys(others, study.banks["greedy"]))
            evaluate(root / "shared", group, others, workers, PROBE)
    finally:
        gc.unfreeze()
        study.banks.clear()
        gc.collect()
        gc.enable()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="?", default=ROOT)
    ap.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--no-probes", action="store_true")
    args = ap.parse_args()
    preload()
    for group in args.groups:
        run(args.folder, group, args.arms, args.workers, not args.no_probes)
