"""Follow the original fine commands in time order; never feed replay into planning."""

from collections import Counter

import numpy as np

from benchmarks.flight198_motion import cell
from benchmarks.flight204_motion import compress, describe, ordinary
from namp.coordinates import project


def map_word(pts, exps):
    for a, b in zip(exps, exps[1:]):
        pts = [project(p, a, b) for p in pts]
    return pts


def command_states(e, path):
    s = e.s.copy()
    states = []
    for y, ev, _, action, _ in path["modal"]:
        if ev or y is None:
            break
        s = np.asarray(e.transition(s, action))
        s[6:9] += e.wind[len(states)]
        if e.event(s):
            break
        states.append(s)
    return states


def continuation(e, frame, fine, upper, states, cache):
    # Raw geometry uses only ordinary cells. Arrival at a terminal stops the
    # compressed path. Credit elapsed fine time only at a matched new cell.
    exp = upper["exp"]
    word = map_word(ordinary(fine), exp)
    exits = compress(word)
    target = ordinary(upper)[1:]
    assert word[0] == tuple(upper["root"])
    lower = len(word) - 1
    summary = Counter(
        chains=1,
        lower=lower,
        loops=lower - len(exits),
        exits=len(exits),
        blocked=int(upper["root_code"] == -1),
        live_jumps=len(target),
        changed=int(bool(exits)),
        lost_all=int(lower > 0 and not exits),
    )
    matched = time = 0
    for (t, point), predicted in zip(exits, target):
        if point != predicted:
            break
        matched += 1
        time = t
    summary.update(matched_jumps=matched, matched_lower=time)
    if matched and matched == len(exits):
        summary["all_exits"] += 1
        if len(target) > matched:
            summary["continues"] += 1
            summary["extra_jumps"] += len(target) - matched
            summary["extra_inferred"] += int(
                any(r[-1] for r in upper["modal"][matched : len(target)])
            )
            summary["first_extra_inferred"] += int(upper["modal"][matched][-1])
    # No held-action assumption on these prefixes: the controls are exactly
    # the ordered original fine controls. Every intermediate projected point
    # must agree at the same physical time under wind, including the stays.
    ok = 0
    for i in range(min(time, len(states))):
        if cell(frame, exp, states[i]) != word[i + 1]:
            break
        ok = i + 1
    agreed = [t for t, _ in exits if t <= ok]
    summary["verified_lower"] += max(agreed, default=0)
    summary["verified_jumps"] += len(agreed)
    for k, path in (("upper", upper), ("fine", fine)):
        desc = describe(e, frame, path, cache)
        summary[k + "_held"] += desc.get("equivalent", 0)
        summary[k + "_progress"] += desc["advance"]
    summary["longer"] += int(summary["upper_held"] > summary["fine_held"])
    summary["twice"] += int(
        summary["fine_held"] > 0 and summary["upper_held"] >= 2 * summary["fine_held"]
    )
    summary["further"] += int(summary["upper_progress"] > summary["fine_progress"] + 1e-9)
    return summary


def depths(e, frame, levels, cache):
    if len(levels) < 2:
        return
    fine = levels[0]
    states = command_states(e, fine)
    axis = int(np.argmax(abs(e.goal)))
    for j, path in enumerate(levels[1:], 1):
        row = continuation(e, frame, fine, path, states, cache)
        row["axis_expanded"] = int(path["exp"][-1][axis] > 0)
        yield j, row
