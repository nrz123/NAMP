"""独立记录正常规划时 PUCT 实际入围的五个方向，便于区分全部候选与可选子集。"""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from experiments.diverse import _save
from experiments.input_grid import prepare, specs
from experiments.input_peak import FRAME, REMAINING
from namp.puct import PUCT


def shortlist(t, g, c, h):
    p, sha = prepare(t, g, c, h, -1)
    original = PUCT.rank
    ranks = []

    def record(node, *args, **kw):
        score, index = original(node, *args, **kw)
        ranks.append(index.tolist())
        return score, index

    with patch.object(PUCT, "rank", record):
        d = p.plan()
    chosen = d.credits[0]
    assert len(ranks) == len(d.credits)
    return dict(
        task=t,
        stream=g,
        case=c,
        remaining=h,
        source=sha,
        policy=chosen.direction.tolist(),
        matrix=chosen.matrix.toarray().tolist(),
        heads=chosen.heads.tolist(),
        shortlist=ranks[0],
        action=d.action,
    )


def run(folder):
    jobs = [(t, g, c, 2) for c, t, g, s in specs() if s < 0]
    jobs.extend((t, "a", FRAME, h) for t, h in REMAINING.items())
    data = []
    for args in jobs:
        data.append(shortlist(*args))
        print(*args, data[-1]["shortlist"], flush=True)
    _save(folder / "policy.json.gz", data)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
