#!/usr/bin/env python
"""Check local model weights against their recorded SHA-256 values.

``environment/model_weights.sha256`` identifies the weight files of the runs reported in the paper, one line per
file: the digest, then the path below the models directory.

Usage:
  python scripts/verify_weights.py --models-dir $MODELS_DIR [--only InternVL3_5-8B-HF,...]
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

RECORD = Path(__file__).resolve().parents[1] / "environment" / "model_weights.sha256"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def recorded() -> list[tuple[str, str]]:
    items = []
    for line in RECORD.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            digest, name = line.split(maxsplit=1)
            items.append((name.strip(), digest))
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--only", default="", help="comma-separated model folders to check")
    parser.add_argument("--skip", default="", help="comma-separated model folders to leave out")
    args = parser.parse_args()
    only = {x for x in args.only.split(",") if x}
    skip = {x for x in args.skip.split(",") if x}
    bad = 0
    for relative, digest in recorded():
        model = relative.split("/", 1)[0]
        if (only and model not in only) or model in skip:
            continue
        path = Path(args.models_dir) / relative
        if not path.exists():
            print(f"MISSING  {relative}")
            bad += 1
            continue
        ok = sha256(path) == digest
        bad += not ok
        print(f"{'OK      ' if ok else 'MISMATCH'} {relative}")
    print("all recorded weights verified" if not bad else f"{bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
