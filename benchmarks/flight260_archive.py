"""Lossless step records, including failed and repeated trajectories."""

import argparse
import gzip
from hashlib import sha256
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight260 import BATCHES


def names():
    for batch in BATCHES:
        for i in range(8):
            yield Path(batch) / f"{i}.csv"
    for i in (0, 1):
        yield Path("serial") / f"stream{i}.csv"


def convert(mode, raw, archive, batch=None):
    records = []
    for rel in names():
        if batch and rel.parent.name != batch:
            continue
        plain = raw / rel
        packed = archive / "traces" / (str(rel) + ".gz")
        if mode == "pack":
            packed.parent.mkdir(parents=True, exist_ok=True)
            data = plain.read_bytes()
            packed.write_bytes(gzip.compress(data, compresslevel=6, mtime=0))
        else:
            plain.parent.mkdir(parents=True, exist_ok=True)
            plain.write_bytes(gzip.decompress(packed.read_bytes()))
        data = plain.read_bytes()
        assert data == gzip.decompress(packed.read_bytes())
        records.append(
            dict(
                path=str(rel), decisions=data.count(b"\n") - 1, sha256=sha256(data).hexdigest()
            )
        )
    if not batch:
        if mode == "pack":
            write(archive / "inventory.csv", records)
        else:
            write(raw / "inventory.csv", records)
            assert (archive / "inventory.csv").read_bytes() == (
                raw / "inventory.csv"
            ).read_bytes()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("pack", "unpack"))
    ap.add_argument("raw", type=Path)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--batch", choices=(*BATCHES, "serial"))
    a = ap.parse_args()
    convert(a.mode, a.raw, a.archive, a.batch)
