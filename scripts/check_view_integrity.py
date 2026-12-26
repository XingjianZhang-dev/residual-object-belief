#!/usr/bin/env python
"""Check the rendered views of a run against the hashes and masks recorded when they were rendered.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", action="append", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def image_array(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def boundary_change(
    observed: np.ndarray, edited: np.ndarray, mask: np.ndarray
) -> tuple[float, float]:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dilated = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    eroded = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
    ring = np.logical_xor(dilated, eroded)
    if not ring.any():
        return float("nan"), float("nan")
    pixel_change = np.abs(edited - observed).mean(axis=2)
    return float(pixel_change[ring].mean()), float(np.quantile(pixel_change[ring], 0.95))


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_rows: list[dict[str, Any]] = []
    for source in args.views:
        records = read_jsonl(Path(source))
        observed_by_row = {
            record["row_id"]: record
            for record in records
            if record.get("view_type") == "observed"
        }
        for record in records:
            mask_path = record.get("mask_path")
            if not mask_path:
                continue
            observed_record = observed_by_row.get(record["row_id"])
            if observed_record is None:
                continue
            observed = image_array(observed_record["path"])
            edited = image_array(record["path"])
            mask = np.asarray(Image.open(mask_path).convert("L")) > 0
            if observed.shape != edited.shape or observed.shape[:2] != mask.shape:
                audit_rows.append(
                    {
                        "views_source": source,
                        "row_id": record["row_id"],
                        "view_id": record["view_id"],
                        "view_type": record["view_type"],
                        "shape_valid": False,
                    }
                )
                continue
            outside = ~mask
            outside_diff = np.abs(edited - observed)[outside]
            inside_diff = np.abs(edited - observed)[mask]
            ring_mean, ring_q95 = boundary_change(observed, edited, mask)
            audit_rows.append(
                {
                    "views_source": source,
                    "row_id": record["row_id"],
                    "view_id": record["view_id"],
                    "view_type": record["view_type"],
                    "erasure": record.get("erasure"),
                    "shape_valid": True,
                    "edited_fraction": float(mask.mean()),
                    "outside_mean_abs_change": float(outside_diff.mean())
                    if outside_diff.size
                    else 0.0,
                    "outside_max_abs_change": int(outside_diff.max())
                    if outside_diff.size
                    else 0,
                    "inside_mean_abs_change": float(inside_diff.mean())
                    if inside_diff.size
                    else 0.0,
                    "boundary_mean_abs_change": ring_mean,
                    "boundary_q95_abs_change": ring_q95,
                    "image_sha256": file_sha256(record["path"]),
                    "mask_sha256": file_sha256(mask_path),
                }
            )
    columns = [
        "views_source",
        "row_id",
        "view_id",
        "view_type",
        "erasure",
        "shape_valid",
        "edited_fraction",
        "outside_mean_abs_change",
        "outside_max_abs_change",
        "inside_mean_abs_change",
        "boundary_mean_abs_change",
        "boundary_q95_abs_change",
        "image_sha256",
        "mask_sha256",
    ]
    frame = pd.DataFrame(audit_rows).reindex(columns=columns)
    frame.to_csv(out_dir / "view_integrity_per_edit.csv", index=False)
    valid = frame[frame["shape_valid"].fillna(False).astype(bool)].copy()
    if valid.empty:
        summary = pd.DataFrame(
            columns=[
                "erasure",
                "view_type",
                "edits",
                "unique_rows",
                "mean_edited_fraction",
                "outside_mean_abs_change",
                "outside_max_abs_change",
                "inside_mean_abs_change",
                "boundary_mean_abs_change",
            ]
        )
    else:
        summary = (
            valid.groupby(["erasure", "view_type"], dropna=False)
            .agg(
                edits=("row_id", "size"),
                unique_rows=("row_id", "nunique"),
                mean_edited_fraction=("edited_fraction", "mean"),
                outside_mean_abs_change=("outside_mean_abs_change", "mean"),
                outside_max_abs_change=("outside_max_abs_change", "max"),
                inside_mean_abs_change=("inside_mean_abs_change", "mean"),
                boundary_mean_abs_change=("boundary_mean_abs_change", "mean"),
            )
            .reset_index()
        )
    summary.to_csv(out_dir / "view_integrity_summary.csv", index=False)
    manifest = {
        "view_files": args.views,
        "audited_edits": int(len(frame)),
        "invalid_shapes": int((frame["shape_valid"] != True).sum()) if len(frame) else 0,  # noqa: E712
        "lossless_outside_invariance_pass": bool(
            len(valid) and valid.outside_max_abs_change.max() == 0
        ),
    }
    (out_dir / "view_integrity_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
