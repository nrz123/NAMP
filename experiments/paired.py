"""R131. Run independent online streams from identical R130 snapshots."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from namp import Config, run_episode
from namp.training import _summary
from scenarios.run import ARMS, GROUPS, ROOT, STREAMS

from .train import COUNTS, read_state


def lane(folder, group, series, arm):
    task, base = GROUPS[group]
    first = base + 2000 + 100 * list(STREAMS).index(series)
    cfg = Config(seed=STREAMS[series], **ARMS[arm])
    (source,) = (ROOT / "history/R130" / group).glob(f"{series}_*.json.gz")
    output = folder / arm / group / series
    output.mkdir(parents=True, exist_ok=False)
    dest = folder / arm / "models" / group / f"{series}.json.gz"
    previous = _summary(read_state(source))
    assert previous["visits"] and previous["c_updates"]
    successes = 0
    for case in range(first, first + COUNTS[group]):
        env = task(case)
        start = perf_counter()
        row = run_episode(env, dest, cfg, source=source)
        row.update(
            group=group,
            series=series,
            case=case,
            arm=arm,
            status=env.event(env.s) or int(env.steps == env.limit),
            elapsed=perf_counter() - start,
        )
        info = row["training"]
        assert info["loaded"] and info["before"] == previous
        previous = info["after"]
        assert row["metrics"]["direction_searches"] == env.steps
        assert row["metrics"]["complete_iterations"] == 3 * env.steps
        successes += int(row["status"] == 1)
        (output / f"{case}.json").write_text(
            json.dumps(row, separators=(",", ":")), encoding="utf-8"
        )
    assert _summary(read_state(dest)) == previous
    print(arm, group, series, successes, "/", COUNTS[group], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    for group in ("low", "regular", "single"):
        for series in STREAMS:
            lane(args.folder, group, series, args.arm)
