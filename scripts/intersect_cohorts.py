#!/usr/bin/env python
"""Intersect cohort files by row id.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--allow", action="append", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--manifest", required=True)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    base_path = Path(args.base)
    allow_paths = [Path(path) for path in args.allow]
    base_rows = read_jsonl(base_path)
    allowed = None
    for path in allow_paths:
        current = {str(row["row_id"]) for row in read_jsonl(path)}
        allowed = current if allowed is None else allowed & current
    allowed = allowed or set()
    output_rows = [row for row in base_rows if str(row["row_id"]) in allowed]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        "base_rows": len(base_rows),
        "intersection_rows": len(output_rows),
        "selection_uses_vlm_outputs": False,
        "base": {"path": str(base_path), "sha256": sha256(base_path)},
        "allow": [
            {"path": str(path), "sha256": sha256(path)} for path in allow_paths
        ],
        "output": {"path": str(out_path), "sha256": sha256(out_path)},
    }
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
