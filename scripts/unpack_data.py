#!/usr/bin/env python
"""Expand the compressed score and view files of data/.

Files larger than 256 KB are distributed as ``*.jsonl.gz``. The library reads either form, but the pipeline scripts
look for ``scores.jsonl`` and ``views.jsonl`` by name: run this once before using them on data/. The compressed
files are kept, so that ``data/MANIFEST.csv`` continues to describe the folder; the expanded files take about 750 MB.

Usage:
  python scripts/unpack_data.py [--data data] [--remove-compressed]
"""
from __future__ import annotations

import argparse
import gzip
import shutil
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default=str(Path(__file__).resolve().parents[1] / "data"))
    parser.add_argument("--remove-compressed", action="store_true", help="delete each *.jsonl.gz once it is expanded")
    args = parser.parse_args()
    count = 0
    for source in sorted(Path(args.data).rglob("*.jsonl.gz")):
        target = source.with_suffix("")
        if not target.exists():
            with gzip.open(source, "rb") as handle, open(target, "wb") as out:
                shutil.copyfileobj(handle, out)
            count += 1
        if args.remove_compressed:
            source.unlink()
    print(f"expanded {count} files under {args.data}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
