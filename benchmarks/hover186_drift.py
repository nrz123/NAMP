"""Re-plan mismatched root-only decisions with the original fitting schedule restored."""

from collections import defaultdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments import hover181 as trial
from experiments.hover180 import CAP, read, snapshot
from experiments.hover180_run import Meter
from experiments.hover184 import RootOnly, describe, settings
from experiments.hover186 import CASES, ROOT
from namp.reuse import CachedUpdates
from namp.training import _digest, training_session


def replay(c, engine, through):
    # The diagnostic hybrid keeps CachedUpdates but takes R185's root fitting branch.
    factory = partial(RootOnly, engine="matrix" if engine == "refit" else engine)
    e = Meter(c)
    with (
        patch.object(trial, "Planner", factory),
        patch.object(trial, "CFG", settings("off_root")[0]),
    ):
        p, _ = trial.setup(e, "auto")
    if engine == "refit":
        p.updates_factory = CachedUpdates
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "s.gz", source=snapshot(trial.stream(c))) as (info, _),
    ):
        assert info["loaded"] and not p.explore
        p.branch += 1
        for t in range(1, through + 1):
            start = e.calls - e.steps if e.steps else 0
            e.ceiling = start + CAP
            d = p.plan()
            if t == through:
                return d, describe(p, d), e.calls - e.steps - start
            p.execute(d)


def analyze(case, t, records):
    variants = {name: replay(case, name, t) for name in ("matrix", "cached", "batch", "refit")}
    for name in ("matrix", "cached", "batch"):
        r = records[name]["records"][t - 1]
        _, obs, n = variants[name]
        assert (r["decision"], r["calls"]) == (obs["decision"], n)
    base = variants["matrix"][0]
    for name, (d, details, n) in variants.items():
        lhs, rhs = ({tuple(a): q for a, q in u.candidates} for u in (base, d))
        print(
            case,
            t,
            name,
            "fits",
            details["fits"],
            "samples",
            n,
            "changed",
            [
                k
                for k in ("action", "passes", "candidates", "verification")
                if _digest(getattr(base, k)) != _digest(getattr(d, k))
            ],
            "unmatched",
            len(lhs.keys() ^ rhs.keys()),
            "max_common_Q",
            max(abs(lhs[k] - rhs[k]) for k in lhs.keys() & rhs.keys()),
            "root_delta",
            max(
                abs(x["after"] - y["after"]) for x, y in zip(base.passes, d.passes, strict=True)
            ),
            flush=True,
        )


def main():
    differences = defaultdict(list)
    for c in CASES:
        z = read(ROOT / f"{c}.json.gz")["data"]["long"]
        for t, (a, b) in enumerate(zip(z["matrix"]["records"], z["batch"]["records"]), 1):
            if a["stop"] or b["stop"]:
                break
            if a["decision"] != b["decision"]:
                differences[c].append(t)
                analyze(c, t, z)
            if a["action"] != b["action"]:
                break
    print("different decision digests", dict(differences))


if __name__ == "__main__":
    main()
