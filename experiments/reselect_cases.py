"""只给 R170 原有的 67 个反例重新选择后续行为，和新样本隔离。"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.reselect import CAP, CFG, Meter, Planner, base, picks, rethink, values
from namp.training import _save, training_session


def prior():
    with (base.ARCHIVE / "diagnosis.csv").open(encoding="utf-8") as fp:
        ids = {
            (r["stream"], int(r["case"]), int(r["step"]))
            for r in csv.DictReader(fp)
            if r["prefix"]
        }
    assert len(ids) == 67
    for i in range(16):
        for r in base.read(base.ARCHIVE / f"batch_{i:02}.json.gz"):
            if r["arm"] != "A":
                continue
            for t, log in enumerate(r["logs"], 1):
                key = r["stream"], r["case"], t
                if key in ids:
                    ids.remove(key)
                    yield key, r, log
    assert not ids


def rerun(key, r, log):
    g, c, t = key
    env = Meter(c)
    p = Planner(env, CFG)
    s = r["steps"][t - 2]["state"]
    with (
        TemporaryDirectory() as tmp,
        training_session(p, Path(tmp) / "r.gz", source=base.checkpoint(g)) as (info, _),
        base.treatment("C"),
    ):
        assert info["before"]["state_sha256"] == r["source"]
        p.branch += 1
        env.s = np.array(s)
        env.steps = t - 1
        rows = log["rows"]
        fixed = log["probes"]["D"]
        j = picks(rows)[0]
        assert fixed["index"] == j == log["choices"]["A"] and fixed["status"] == "extended"
        assert log["choices"]["D"] == np.argmax(values(rows, [fixed]))
        item = rethink(p, rows, j, CAP - log["base"], {})
        return dict(case=c, stream=g, step=t, item=item)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    folder.mkdir(exist_ok=True, parents=True)
    for key, r, log in prior():
        target = folder / ("%s_%d_%d.json.gz" % key)
        if not target.exists():
            z = rerun(key, r, log)
            _save(target, z)
            print(*key, z["item"]["status"], flush=True)
