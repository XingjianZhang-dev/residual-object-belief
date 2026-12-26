#!/usr/bin/env python
"""Select the 500-image cohort on which every model is run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows-file", required=True)
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--num-rows", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260810)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    input_path = Path(args.rows_file)
    rows = read_jsonl(input_path)
    ranked = sorted(
        rows,
        key=lambda row: hashlib.sha256(
            f"{args.seed}:model-diversity:{row['row_id']}".encode()
        ).hexdigest(),
    )
    selected = []
    for row in ranked[: min(args.num_rows, len(ranked))]:
        record = dict(row)
        record["parent_split"] = row.get("split")
        record["split"] = "model_diversity"
        record["model_diversity_selection_outcome_blind"] = True
        selected.append(record)
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "input": str(input_path.resolve()),
        "input_sha256": sha256_file(input_path),
        "output": str(out_path.resolve()),
        "output_sha256": sha256_file(out_path),
        "selection_unit": "image/row",
        "selection": "deterministic SHA-256 uniform ranking",
        "uses_model_outputs": False,
        "seed": args.seed,
        "requested_rows": args.num_rows,
        "selected_rows": len(selected),
        "unique_images": len({int(row["image_id"]) for row in selected}),
    }
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
