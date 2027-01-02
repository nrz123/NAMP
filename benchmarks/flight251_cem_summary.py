"""Recheck the mean-forecast CEM runs against R251 and their own nominal versions."""

import argparse
from collections import defaultdict
from pathlib import Path

from benchmarks import flight242_summary as paired
from benchmarks import flight247_summary as historical
from benchmarks import flight250_effects as effects
from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight251 import COLUMNS, SCOPES, cases, designs
from benchmarks.flight251_cem import ARMS


def route_diagnostics(main, pairs):
    """Distinguish early warnings from actual policy losses on discordant tasks."""

    def key(r):
        return r["scene"], int(r["seed"]), r["task"]

    episodes = {key(r): r for r in effects.read(main, "risk")}
    post = defaultdict(list)
    for r in effects.read(main, "postkick"):
        post[key(r)].append(r)
    for pair in pairs:
        if pair["comparison"] != "R251" or pair["cut"] or not int(pair["gain"]):
            continue
        episode = episodes[key(pair)]
        assert pair["after"] == episode["outcome"]
        early = [r for r in post[key(pair)] if int(episode["steps"]) - int(r["step"]) >= 2]
        flagged = [r for r in early if r["bad_draws"] in ("1", "2")]
        invalid = [r for r in flagged if int(r["lost"])]
        yield dict(
            scene=pair["scene"],
            seed=pair["seed"],
            task=pair["task"],
            reference=pair["reference"],
            before=pair["before"],
            after=pair["after"],
            gain=pair["gain"],
            early_probe=int(int(episode["lead_fragile"] or -1) >= 2),
            early_selected=int(bool(flagged)),
            early_lost=int(bool(invalid)),
            early_reserve=int(any(r["backup_reaches"] == "1" for r in invalid)),
        )


def analyze(main, traces, out, *, main_traces=None):
    base = trials((main_traces or main / "traces").glob("*.csv"), COLUMNS)
    data = trials(traces.glob("*.csv"), COLUMNS)
    keys = sorted((n, s, t) for i in range(8) for n, _, s, t, _ in cases(i))
    assert len(set(keys)) == len(keys) == 832
    assert set(data) == {(*k, a) for k in keys for a in ARMS}
    original = {
        (r["scene"], int(r["seed"]), r["task"], r["arm"]): r
        for r in effects.read(main, "episodes")
    }
    envs = dict(designs())
    results = []
    pairs = []
    for key in keys:
        for a, b in (("D8", "CEM8"), ("D24", "CEM")):
            seq = {v: base[(*key, v)] for v in (b, "R251")}
            seq[a] = data[(*key, a)]
            # With fewer than two kicks, the conditional mean must be zero.
            for x, y in zip(seq[a][:2], seq[b][:2]):
                if not x["cut"] and not y["cut"]:
                    paired.same_history(x, y, ("arm",))
            row = historical.audit_episode(key, envs[key[0]], b, seq[a])
            row["arm"] = a
            results.append(row)
            outcomes = {v: original[(*key, v)] for v in (b, "R251")}
            outcomes[a] = row
            pairs.extend(
                paired.compare(key, i, j, seq, outcomes) for i, j in ((a, "R251"), (b, a))
            )
    totals = []
    contrasts = []
    for scope, scopes in [(s, ((s, ids),)) for s, ids in SCOPES] + [
        ("persistent_combined", SCOPES[:2]),
        ("all", SCOPES),
    ]:
        seeds = {s for _, ids in scopes for s in ids}
        for a in ARMS:
            records = [r for r in results if r["seed"] in seeds and r["arm"] == a]
            totals.append(historical.totals(scope, a, records, metrics=historical.CORE))
        for ref in (*ARMS, "CEM8", "CEM"):
            records = [r for r in pairs if r["seed"] in seeds and r["reference"] == ref]
            contrasts.append(dict(scope=scope, **effects.estimate(records, scopes)))
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in (
        ("summary", totals),
        ("pairs", pairs),
        ("contrasts", contrasts),
        ("episodes", results),
        ("discordant", list(route_diagnostics(main, pairs))),
    ):
        if rows:
            write(out / (name + ".csv"), rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("main", type=Path)
    ap.add_argument("traces", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--main-traces", type=Path)
    args = ap.parse_args()
    analyze(args.main, args.traces, args.output, main_traces=args.main_traces)
