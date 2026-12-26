#!/usr/bin/env python
r"""Freeze control locations matched to each surviving object on local image statistics.

Runs without any model output.

Usage:
  python scripts/place_statistics_controls.py --rows-file data/cohorts/coco_2000.jsonl \
      --ann-file .../instances_val2017.json --image-dir .../val2017 --out-dir data/placements/controls_statistics [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief import cohorts, localstats, stages  # noqa: E402
from residual_belief.io import sha256_file, write_json_atomic, write_jsonl_atomic  # noqa: E402

MAX_RESIDUALS = 12


def prepare(row: dict, decode) -> tuple[np.ndarray, localstats.FeatureMaps, np.ndarray, tuple]:
    image = np.asarray(Image.open(row["image_path"]).convert("RGB"))
    height, width = image.shape[:2]
    if (height, width) != (int(row["height"]), int(row["width"])):
        raise ValueError(f"{row['row_id']}: image size differs from annotation")
    target_rect = localstats.effective_rect(decode(row["target_annotation"], height, width))
    target_erased = localstats.box_replace(image, target_rect)
    maps = localstats.feature_maps(target_erased)
    forbidden = localstats.forbidden_mask_box(row, decode, target_rect)
    return target_erased, maps, forbidden, target_rect


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows-file", required=True)
    parser.add_argument("--ann-file", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--row-ids", default=None, help="optional id list; default all rows")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    decode = stages.coco_rows().decode_coco_mask
    rows = cohorts.load_rows(Path(args.rows_file), Path(args.ann_file), Path(args.image_dir), None)
    if args.row_ids:
        wanted = set(cohorts.read_id_list(Path(args.row_ids)))
        rows = [row for row in rows if row["row_id"] in wanted]
    if args.limit:
        rows = rows[: args.limit]

    # Pass 1: source statistics and their population scales.
    sources = []
    for row in rows:
        _, maps, _, _ = prepare(row, decode)
        for ann in cohorts.top_residuals(row, MAX_RESIDUALS):
            rect = localstats.effective_rect(decode(ann, int(row["height"]), int(row["width"])))
            values = localstats.rect_features(maps, *rect)
            sources.append([float(values[name]) for name in localstats.FEATURES])
    source_array = np.asarray(sources, dtype=np.float64)
    scales = {name: float(source_array[:, k].std(ddof=1)) for k, name in enumerate(localstats.FEATURES)}
    if any(not np.isfinite(v) or v <= 0 for v in scales.values()):
        raise ValueError(f"degenerate feature scale: {scales}")

    # Pass 2: placements.
    records = []
    for row in rows:
        _, maps, forbidden, _ = prepare(row, decode)
        for ann in cohorts.top_residuals(row, MAX_RESIDUALS):
            mask = decode(ann, int(row["height"]), int(row["width"]))
            choice = localstats.choose_localstat_control(
                maps, forbidden, mask, scales, row["row_id"], int(ann["id"])
            )
            records.append({"row_id": row["row_id"], "residual_annotation_id": int(ann["id"]), **choice})
    out_dir = Path(args.out_dir)
    write_jsonl_atomic(out_dir / "placements.jsonl", records)
    code_files = [Path(localstats.__file__), Path(__file__), Path(cohorts.__file__)]
    valid = [r for r in records if r.get("valid")]
    manifest = {
        "purpose": "Outcome-blind local-statistics control placements for attribution; computed before any model output.",
        "rows": len(rows),
        "surviving_objects": len(records),
        "valid_placements": len(valid),
        "invalid_reasons": {
            reason: sum(1 for r in records if r.get("reason") == reason)
            for reason in sorted({r.get("reason") for r in records if not r.get("valid")})
        },
        "median_standardized_distance": float(np.median([r["standardized_distance"] for r in valid])) if valid else None,
        "feature_scales": scales,
        "features": localstats.FEATURES,
        "edge_threshold": localstats.EDGE_THRESHOLD,
        "max_residuals": MAX_RESIDUALS,
        "inputs_sha256": {
            "rows_file": sha256_file(args.rows_file),
            "ann_file": sha256_file(args.ann_file),
        },
        "code_sha256": {p.name: sha256_file(p) for p in code_files},
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seconds": round(time.perf_counter() - started, 1),
        "placements_sha256": sha256_file(out_dir / "placements.jsonl"),
    }
    write_json_atomic(out_dir / "placements_manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ["rows", "surviving_objects", "valid_placements", "invalid_reasons", "seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
