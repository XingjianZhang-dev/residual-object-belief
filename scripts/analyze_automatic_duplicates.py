#!/usr/bin/env python
"""Automatic pipeline: images in which the detector finds a second instance of the target's category.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--automatic-rows", required=True)
    parser.add_argument("--detector-model", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--min-confidence", type=float, default=0.25)
    parser.add_argument("--selected-match-iou", type=float, default=0.50)
    parser.add_argument("--selected-overlap-iou", type=float, default=0.30)
    parser.add_argument("--dedup-iou", type=float, default=0.50)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def box_iou(left: list[float], right: list[float]) -> float:
    ix1, iy1 = max(left[0], right[0]), max(left[1], right[1])
    ix2, iy2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    return intersection / max(1e-12, left_area + right_area - intersection)


def deduplicate(predictions: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for prediction in sorted(predictions, key=lambda item: -item["score"]):
        if all(box_iou(prediction["box"], prior["box"]) < threshold for prior in kept):
            kept.append(prediction)
    return kept


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    rows_path = Path(args.automatic_rows)
    rows = read_jsonl(rows_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = out_dir / "automatic_detector_multiplicity_audit.jsonl"
    strict_path = out_dir / "strict_automatic_rows.jsonl"
    existing = read_jsonl(audit_path) if audit_path.exists() else []
    by_row = {str(row["row_id"]): row for row in existing}
    pending = [row for row in rows if str(row["row_id"]) not in by_row]
    peak_memory_mib = None
    if pending:
        import torch
        from modelscope.pipelines import pipeline
        from modelscope.utils.constant import Tasks

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        detector = pipeline(
            Tasks.image_object_detection,
            model=args.detector_model,
            trust_remote_code=True,
        )
        for row in tqdm(pending, desc="automatic-multiplicity-audit"):
            result = detector(str(row["image_path"]))
            same_label = []
            for score, label, box in zip(
                result.get("scores", []),
                result.get("labels", []),
                result.get("boxes", []),
            ):
                if float(score) < args.min_confidence or str(label) != row["target_category"]:
                    continue
                same_label.append(
                    {"score": float(score), "box": [float(value) for value in box]}
                )
            distinct = deduplicate(same_label, args.dedup_iou)
            selected_box = [float(value) for value in row["detector_box"]]
            for prediction in distinct:
                prediction["selected_box_iou"] = box_iou(
                    prediction["box"], selected_box
                )
            selected_reproduced = any(
                prediction["selected_box_iou"] >= args.selected_match_iou
                for prediction in distinct
            )
            additional = [
                prediction
                for prediction in distinct
                if prediction["selected_box_iou"] < args.selected_overlap_iou
            ]
            record = {
                "row_id": row["row_id"],
                "image_id": int(row["image_id"]),
                "target_category": row["target_category"],
                "selected_detector_box": selected_box,
                "same_label_predictions_after_dedup": distinct,
                "same_label_prediction_count": len(distinct),
                "selected_prediction_reproduced": selected_reproduced,
                "additional_same_label_prediction_count": len(additional),
                "strict_automatic_unique": selected_reproduced and len(additional) == 0,
                "selection_uses_ground_truth": False,
            }
            append_jsonl(audit_path, record)
            by_row[str(row["row_id"])] = record
        if torch.cuda.is_available():
            peak_memory_mib = torch.cuda.max_memory_allocated() / (1024**2)

    audit_rows = [by_row[str(row["row_id"])] for row in rows]
    write_jsonl(audit_path, audit_rows)
    strict_ids = {
        str(row["row_id"]) for row in audit_rows if row["strict_automatic_unique"]
    }
    strict_rows = [row for row in rows if str(row["row_id"]) in strict_ids]
    write_jsonl(strict_path, strict_rows)
    input_by_category = Counter(row["target_category"] for row in audit_rows)
    strict_by_category = Counter(
        row["target_category"] for row in audit_rows if row["strict_automatic_unique"]
    )
    additional_by_category = Counter(
        row["target_category"]
        for row in audit_rows
        if int(row["additional_same_label_prediction_count"]) > 0
    )
    with (out_dir / "automatic_multiplicity_by_category.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "target_category",
                "input_rows",
                "additional_same_label_rows",
                "strict_rows",
                "strict_retained_fraction",
            ],
        )
        writer.writeheader()
        for category in sorted(input_by_category):
            writer.writerow(
                {
                    "target_category": category,
                    "input_rows": input_by_category[category],
                    "additional_same_label_rows": additional_by_category[category],
                    "strict_rows": strict_by_category[category],
                    "strict_retained_fraction": strict_by_category[category]
                    / input_by_category[category],
                }
            )
    manifest = {
        "input_rows": len(rows),
        "audited_rows": len(audit_rows),
        "selected_reproduced_rows": sum(
            bool(row["selected_prediction_reproduced"]) for row in audit_rows
        ),
        "additional_same_label_rows": sum(
            int(row["additional_same_label_prediction_count"]) > 0
            for row in audit_rows
        ),
        "strict_rows": len(strict_rows),
        "strict_retained_fraction": len(strict_rows) / len(rows) if rows else None,
        "selection_uses_ground_truth": False,
        "detector_model": args.detector_model,
        "min_confidence": args.min_confidence,
        "selected_match_iou": args.selected_match_iou,
        "selected_overlap_iou": args.selected_overlap_iou,
        "dedup_iou": args.dedup_iou,
        "input_rows_sha256": sha256(rows_path),
        "audit_sha256": sha256(audit_path),
        "strict_rows_sha256": sha256(strict_path),
        "runtime_seconds": time.perf_counter() - started,
        "cuda_peak_memory_allocated_mib": peak_memory_mib,
    }
    (out_dir / "automatic_detector_multiplicity_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
