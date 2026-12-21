"""不挂计数钩子，按存档的两条流独立重算 H 首决策。"""

from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.hover180 import CFG, FINE, Hover, read, snapshot
from experiments.hover181 import stream
from experiments.hover182 import CASES, ROOT
from namp.coordinates import FineFrame
from namp.planner import Planner
from namp.training import training_session


def check(c, scale):
    tr = read(ROOT / f"{c}.json.gz")["data"]["trace"]["auto_" + scale]
    e = Hover(c)
    p = Planner(e, CFG if scale == "full" else FINE)
    h = tuple(v["width"] for v in p.boundary.precision)
    p.boundary.frame = FineFrame(h, p.boundary.frame.origin)
    assert list(h) == tr["used"]
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "r.gz", source=snapshot(stream(c))) as (info, _),
    ):
        assert info["before"]["state_sha256"] == tr["source"]
        p.branch += 1
        decision = p.plan()
    assert e.calls == tr["paid"]
    assert list(decision.action) == tr["action"]
    assert [r["path"] for r in decision.passes] == [
        [g["exp"] for g in gs[1:]] for gs in tr["levels"]
    ]
    print(c, scale, e.calls, "ok")


if __name__ == "__main__":
    for c in CASES[:2]:
        for scale in ("fine", "full"):
            check(c, scale)
