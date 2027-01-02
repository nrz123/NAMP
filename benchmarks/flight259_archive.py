"""Lossless archive of stepwise flight records. Public CSV summaries stay uncompressed."""

import argparse
import csv
import gzip
from pathlib import Path

from benchmarks.flight234_summary import write
from benchmarks.flight238_summary import trials
from benchmarks.flight259 import ARMS, COLUMNS


def split(source, out):
    groups = trials(source.glob("*.csv"), COLUMNS)
    assert len(groups) == len(ARMS) * 960
    out.mkdir(exist_ok=True, parents=True)
    for arm in ARMS:
        keys = sorted(k for k in groups if k[3] == arm)
        assert len(keys) == 960
        for i in range(0, len(keys), 240):
            write(
                out / f"{arm}_{i // 240}.csv", [r for k in keys[i : i + 240] for r in groups[k]]
            )


def compress(path, dest):
    raw = path.read_bytes()
    blob = gzip.compress(raw, compresslevel=6, mtime=0)
    assert gzip.decompress(blob) == raw
    dest.mkdir(exist_ok=True, parents=True)
    (dest / (path.name + ".gz")).write_bytes(blob)


def limits(source, out):
    out.mkdir(exist_ok=True, parents=True)
    for i in range(2):
        with (source / f"stream{i}.csv").open(newline="") as fp:
            rows = list(csv.DictReader(fp))
        keys = list(dict.fromkeys((r["scene"], r["seed"], r["task"]) for r in rows))
        assert len(keys) == 32
        for j in range(0, 32, 8):
            group = set(keys[j : j + 8])
            write(
                out / f"stream{i}_{j // 8}.csv",
                [r for r in rows if (r["scene"], r["seed"], r["task"]) in group],
            )


def unpack(source, out):
    for sub in ("traces", "caps", "validation"):
        files = sorted((source / sub).glob("*.csv.gz"))
        assert files
        (out / sub).mkdir(exist_ok=True, parents=True)
        for f in files:
            (out / sub / f.stem).write_bytes(gzip.decompress(f.read_bytes()))


def pack(source, out):
    for sub in ("traces", "caps", "validation"):
        for f in sorted((source / sub).glob("*.csv")):
            if sub == "caps" and not f.stem.startswith(("stream", "reverse0", "reverse1")):
                continue
            compress(f, out / sub)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("split", "limits", "pack", "unpack"))
    ap.add_argument("source", type=Path)
    ap.add_argument("dest", type=Path)
    a = ap.parse_args()
    {"split": split, "limits": limits, "pack": pack, "unpack": unpack}[a.mode](a.source, a.dest)
