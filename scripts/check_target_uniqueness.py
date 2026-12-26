#!/usr/bin/env python
"""Detector audit of target uniqueness: is another instance of the category visible in the image?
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
    parser.add_argument("--rows", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--detector-model", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--min-confidence", type=float, default=0.25)
    parser.add_argument(
        "--target-overlap-iou",
        type=float,
        default=0.30,
        help="Same-label predictions below this IoU with the target GT count as additional instances.",
    )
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
    rows_path = Path(args.rows)
    annotations_path = Path(args.annotations)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = out_dir / "detector_semantic_uniqueness_audit.jsonl"
    strict_path = out_dir / "strict_detector_rows.jsonl"
    rows = read_jsonl(rows_path)
    coco = json.loads(annotations_path.read_text(encoding="utf-8"))
    images = {int(image["id"]): image for image in coco["images"]}
    annotations = {int(ann["id"]): ann for ann in coco["annotations"]}
    existing = read_jsonl(audit_path) if audit_path.exists() else []
    audit_by_row = {str(record["row_id"]): record for record in existing}
    pending = [row for row in rows if str(row["row_id"]) not in audit_by_row]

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
        for row in tqdm(pending, desc="semantic-uniqueness-detector"):
            image_id = int(row["image_id"])
            target_ann = annotations[int(row["target_annotation_id"])]
            x, y, width, height = [float(value) for value in target_ann["bbox"]]
            target_box = [x, y, x + width, y + height]
            image_path = Path(args.image_dir) / images[image_id]["file_name"]
            result = detector(str(image_path))
            same_label = []
            for score, label, box in zip(
                result.get("scores", []),
                result.get("labels", []),
                result.get("boxes", []),
            ):
                if float(score) < args.min_confidence or str(label) != row["target_category"]:
                    continue
                same_label.append(
                    {
                        "score": float(score),
                        "box": [float(value) for value in box],
                    }
                )
            distinct = deduplicate(same_label, args.dedup_iou)
            for prediction in distinct:
                prediction["target_iou"] = box_iou(prediction["box"], target_box)
            additional = [
                prediction
                for prediction in distinct
                if prediction["target_iou"] < args.target_overlap_iou
            ]
            target_detected = any(
                prediction["target_iou"] >= args.target_overlap_iou
                for prediction in distinct
            )
            record = {
                "row_id": row["row_id"],
                "image_id": image_id,
                "target_annotation_id": int(row["target_annotation_id"]),
                "target_category": row["target_category"],
                "target_box": target_box,
                "same_label_predictions_after_dedup": distinct,
                "same_label_prediction_count": len(distinct),
                "additional_same_label_prediction_count": len(additional),
                "target_same_label_detected": target_detected,
                # A detector miss cannot certify semantic uniqueness.  The
                # strict subset therefore requires positive evidence that the
                # auditor can detect the annotated target in this image as well
                # as zero spatially distinct same-label predictions.
                "strict_detector_unique": target_detected and len(additional) == 0,
                "selection_uses_vlm_outputs": False,
                "detector_model": args.detector_model,
            }
            append_jsonl(audit_path, record)
            audit_by_row[str(row["row_id"])] = record
        if torch.cuda.is_available():
            peak_memory_mib = torch.cuda.max_memory_allocated() / (1024**2)

    audit_rows = [audit_by_row[str(row["row_id"])] for row in rows]
    write_jsonl(audit_path, audit_rows)
    strict_ids = {
        str(record["row_id"])
        for record in audit_rows
        if record["strict_detector_unique"]
    }
    strict_rows = []
    for row in rows:
        if str(row["row_id"]) in strict_ids:
            output = dict(row)
            output["semantic_uniqueness_filter"] = (
                "all_coco_annotations_unique_and_no_spatially_distinct_independent_detector_match"
            )
            output["selection_uses_vlm_outputs"] = False
            strict_rows.append(output)
    write_jsonl(strict_path, strict_rows)
    input_by_category = Counter(record["target_category"] for record in audit_rows)
    detected_by_category = Counter(
        record["target_category"]
        for record in audit_rows
        if record["target_same_label_detected"]
    )
    additional_by_category = Counter(
        record["target_category"]
        for record in audit_rows
        if int(record["additional_same_label_prediction_count"]) > 0
    )
    strict_by_category = Counter(
        record["target_category"]
        for record in audit_rows
        if record["strict_detector_unique"]
    )
    with (out_dir / "detector_semantic_uniqueness_by_category.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "target_category",
                "input_rows",
                "target_detected_rows",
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
                    "target_detected_rows": detected_by_category[category],
                    "additional_same_label_rows": additional_by_category[category],
                    "strict_rows": strict_by_category[category],
                    "strict_retained_fraction": (
                        strict_by_category[category] / input_by_category[category]
                    ),
                }
            )
    manifest = {
        "input_rows": len(rows),
        "audited_rows": len(audit_rows),
        "strict_rows": len(strict_rows),
        "excluded_rows": len(rows) - len(strict_rows),
        "strict_retained_fraction": len(strict_rows) / len(rows) if rows else None,
        "selection_uses_vlm_outputs": False,
        "detector_model": args.detector_model,
        "min_confidence": args.min_confidence,
        "target_overlap_iou": args.target_overlap_iou,
        "dedup_iou": args.dedup_iou,
        "target_detected_rows": sum(
            bool(record["target_same_label_detected"]) for record in audit_rows
        ),
        "additional_same_label_rows": sum(
            int(record["additional_same_label_prediction_count"]) > 0
            for record in audit_rows
        ),
        "strict_rows_by_category": dict(sorted(strict_by_category.items())),
        "additional_same_label_rows_by_category": dict(
            sorted(additional_by_category.items())
        ),
        "criterion": "target is independently detected and no deduplicated same-label prediction has IoU below target-overlap threshold",
        "input_rows_sha256": sha256(rows_path),
        "annotations_sha256": sha256(annotations_path),
        "audit_sha256": sha256(audit_path),
        "strict_rows_sha256": sha256(strict_path),
        "runtime_seconds": time.perf_counter() - started,
        "cuda_peak_memory_allocated_mib": peak_memory_mib,
    }
    (out_dir / "detector_semantic_uniqueness_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
