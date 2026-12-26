#!/usr/bin/env python
"""Views of the automatic pipeline, in which a detector selects, localizes and verifies every target.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from residual_belief.render.target_views import (
    ErasureEngine,
    mask_bounds,
    matched_random_mask,
    save_mask,
    save_rgb,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows-file", required=True)
    parser.add_argument("--ann-file", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--detector-model", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-rows", type=int, default=None)
    parser.add_argument("--min-confidence", type=float, default=0.25)
    parser.add_argument("--min-area-frac", type=float, default=0.002)
    parser.add_argument("--max-area-frac", type=float, default=0.40)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def box_mask(box: list[float], height: int, width: int) -> np.ndarray:
    x1, y1, x2, y2 = box
    left = max(0, min(width - 1, int(np.floor(x1))))
    top = max(0, min(height - 1, int(np.floor(y1))))
    right = max(left + 1, min(width, int(np.ceil(x2))))
    bottom = max(top + 1, min(height, int(np.ceil(y2))))
    mask = np.zeros((height, width), dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def box_iou(left: list[float], right: list[float]) -> float:
    ix1, iy1 = max(left[0], right[0]), max(left[1], right[1])
    ix2, iy2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    return intersection / max(1e-12, left_area + right_area - intersection)


def gt_diagnostics(
    prediction: dict[str, Any], annotations: list[dict[str, Any]], categories: dict[int, str]
) -> dict[str, Any]:
    scored = []
    for ann in annotations:
        x, y, width, height = [float(value) for value in ann["bbox"]]
        gt_box = [x, y, x + width, y + height]
        scored.append(
            (
                box_iou(prediction["box"], gt_box),
                categories[int(ann["category_id"])],
                int(ann["id"]),
            )
        )
    same = [record for record in scored if record[1] == prediction["label"]]
    best_same = max(same, default=(0.0, None, None), key=lambda record: record[0])
    best_any = max(scored, default=(0.0, None, None), key=lambda record: record[0])
    return {
        "evaluation_gt_read_after_selection": True,
        "evaluation_same_label_present": bool(same),
        "evaluation_same_label_best_iou": float(best_same[0]),
        "evaluation_same_label_best_annotation_id": best_same[2],
        "evaluation_best_any_iou": float(best_any[0]),
        "evaluation_best_any_label": best_any[1],
        "evaluation_best_any_annotation_id": best_any[2],
    }


def eligible_predictions(
    result: dict[str, Any], height: int, width: int, args: argparse.Namespace
) -> list[dict[str, Any]]:
    predictions = []
    image_area = float(height * width)
    for index, (score, label, box) in enumerate(
        zip(result.get("scores", []), result.get("labels", []), result.get("boxes", []))
    ):
        box_values = [float(value) for value in box]
        area_frac = (
            max(0.0, box_values[2] - box_values[0])
            * max(0.0, box_values[3] - box_values[1])
            / image_area
        )
        if float(score) < args.min_confidence:
            continue
        predictions.append(
            {
                "detector_index": index,
                "score": float(score),
                "label": str(label),
                "box": box_values,
                "area_frac": float(area_frac),
                "eligible_target_area": args.min_area_frac <= area_frac <= args.max_area_frac,
            }
        )
    return predictions


def render_views(
    image_path: Path,
    image_id: int,
    prediction: dict[str, Any],
    predictions: list[dict[str, Any]],
    out_dir: Path,
) -> list[dict[str, Any]]:
    image = np.asarray(Image.open(image_path).convert("RGB"))
    height, width = image.shape[:2]
    row_id = f"auto_{image_id}"
    row_dir = out_dir / "views" / row_id
    engine = ErasureEngine("bbox_mean")
    target_mask = box_mask(prediction["box"], height, width)
    erased, effective = engine.erase(image, target_mask)
    bounds = mask_bounds(target_mask, padding_fraction=0.10)
    assert bounds is not None
    x1, y1, x2, y2 = bounds
    crop = image[y1:y2, x1:x2].copy()

    detected_union = np.zeros((height, width), dtype=bool)
    for candidate in predictions:
        detected_union |= box_mask(candidate["box"], height, width)
    random_source = matched_random_mask(
        target_mask,
        detected_union,
        row_id,
        0,
        effective_mask_fn=engine.effective_mask,
    )
    random_image, random_effective = engine.erase(image, random_source)
    random_overlap = float(
        np.logical_and(random_effective, detected_union).sum()
        / max(1, int(random_effective.sum()))
    )
    common = {
        "row_id": row_id,
        "image_id": image_id,
        "target_category": prediction["label"],
        "detector_score": prediction["score"],
        "detector_box": prediction["box"],
        "target_area_frac": prediction["area_frac"],
        "object_count": len(predictions),
        "erasure": "automatic_bbox_mean",
        "automatic_inference_uses_gt": False,
    }
    views = [
        {
            **common,
            "view_id": "observed",
            "view_type": "observed",
            "path": str(image_path),
            "edited_pixels": 0,
        },
        {
            **common,
            "view_id": "target_crop",
            "view_type": "target_crop",
            "path": save_rgb(crop, row_dir / "target_crop.png"),
            "edited_pixels": 0,
        },
        {
            **common,
            "view_id": "target_erased",
            "view_type": "target_erased",
            "path": save_rgb(erased, row_dir / "target_erased.png"),
            "mask_path": save_mask(effective, row_dir / "target_erased_mask.png"),
            "edited_pixels": int(effective.sum()),
        },
        {
            **common,
            "view_id": "target_matched_random_edit",
            "view_type": "target_matched_random_edit",
            "path": save_rgb(random_image, row_dir / "target_matched_random_edit.png"),
            "mask_path": save_mask(
                random_effective, row_dir / "target_matched_random_edit_mask.png"
            ),
            "edited_pixels": int(random_effective.sum()),
            "control_overlaps_detected_fraction": random_overlap,
            "control_valid_zero_detected_overlap": bool(random_overlap == 0),
        },
    ]
    other = [
        candidate
        for candidate in predictions
        if candidate["detector_index"] != prediction["detector_index"]
        and box_iou(candidate["box"], prediction["box"]) < 0.10
    ]
    if other:
        other.sort(
            key=lambda candidate: (
                abs(candidate["area_frac"] - prediction["area_frac"]),
                -candidate["score"],
                candidate["detector_index"],
            )
        )
        wrong = other[0]
        wrong_image, wrong_effective = engine.erase(
            image, box_mask(wrong["box"], height, width)
        )
        views.append(
            {
                **common,
                "view_id": "wrong_object_erased",
                "view_type": "wrong_object_erased",
                "path": save_rgb(wrong_image, row_dir / "wrong_object_erased.png"),
                "mask_path": save_mask(
                    wrong_effective, row_dir / "wrong_object_erased_mask.png"
                ),
                "edited_pixels": int(wrong_effective.sum()),
                "wrong_detector_label": wrong["label"],
                "wrong_detector_score": wrong["score"],
                "wrong_detector_box": wrong["box"],
            }
        )
    return views


def main() -> int:
    run_started = time.perf_counter()
    args = parse_args()
    rows = read_jsonl(Path(args.rows_file))
    if args.num_rows is not None:
        rows = rows[: args.num_rows]
    coco = json.loads(Path(args.ann_file).read_text(encoding="utf-8"))
    images = {int(image["id"]): image for image in coco["images"]}
    categories = {int(category["id"]): category["name"] for category in coco["categories"]}
    anns_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in coco["annotations"]:
        if not ann.get("iscrowd", 0):
            anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    attempts_path = out_dir / "detector_attempts.jsonl"
    auto_rows_path = out_dir / "automatic_rows.jsonl"
    views_path = out_dir / "views.jsonl"
    existing_attempts = read_jsonl(attempts_path) if attempts_path.exists() else []
    existing_rows = read_jsonl(auto_rows_path) if auto_rows_path.exists() else []
    existing_views = read_jsonl(views_path) if views_path.exists() else []
    row_ids_present = {str(row["row_id"]) for row in existing_rows}
    base_views_present: dict[str, set[str]] = {}
    for view in existing_views:
        base_views_present.setdefault(str(view["row_id"]), set()).add(
            str(view["view_type"])
        )
    required_views = {
        "observed",
        "target_crop",
        "target_erased",
        "target_matched_random_edit",
    }
    completed = set()
    for record in existing_attempts:
        image_id = int(record["image_id"])
        if record.get("status") == "no_eligible_prediction":
            completed.add(image_id)
        elif record.get("status") == "selected":
            row_id = str(record.get("row_id", f"auto_{image_id}"))
            if row_id in row_ids_present and required_views.issubset(
                base_views_present.get(row_id, set())
            ):
                completed.add(image_id)
    pending = [row for row in rows if int(row["image_id"]) not in completed]
    detector_seconds = 0.0
    peak_memory_mib = None
    if pending:
        import torch
        from modelscope.pipelines import pipeline
        from modelscope.utils.constant import Tasks

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        detector_started = time.perf_counter()
        detector = pipeline(
            Tasks.image_object_detection,
            model=args.detector_model,
            trust_remote_code=True,
        )
        for row in tqdm(pending, desc="automatic-detector"):
            image_id = int(row["image_id"])
            image_meta = images[image_id]
            image_path = Path(args.image_dir) / image_meta["file_name"]
            result = detector(str(image_path))
            predictions = eligible_predictions(
                result, int(image_meta["height"]), int(image_meta["width"]), args
            )
            eligible = [candidate for candidate in predictions if candidate["eligible_target_area"]]
            eligible.sort(key=lambda candidate: (-candidate["score"], candidate["detector_index"]))
            if not eligible:
                append_jsonl(
                    attempts_path,
                    [{"image_id": image_id, "status": "no_eligible_prediction"}],
                )
                continue
            selected = eligible[0]
            diagnostics = gt_diagnostics(
                selected, anns_by_image.get(image_id, []), categories
            )
            auto_row = {
                "row_id": f"auto_{image_id}",
                "image_id": image_id,
                "image_path": str(image_path),
                "target_category": selected["label"],
                "detector_score": selected["score"],
                "detector_box": selected["box"],
                "detector_area_frac": selected["area_frac"],
                "automatic_inference_uses_gt": False,
                **diagnostics,
            }
            views = render_views(
                image_path, image_id, selected, predictions, out_dir
            )
            append_jsonl(auto_rows_path, [auto_row])
            append_jsonl(views_path, views)
            append_jsonl(
                attempts_path,
                [{"image_id": image_id, "status": "selected", "row_id": auto_row["row_id"]}],
            )
        detector_seconds = time.perf_counter() - detector_started
        if torch.cuda.is_available():
            peak_memory_mib = torch.cuda.max_memory_allocated() / (1024**2)

    # Repair duplicate records left by a process interrupted between the three
    # append-only manifests. Last-write wins and every key is deterministic.
    attempt_map = {
        int(record["image_id"]): record for record in read_jsonl(attempts_path)
    }
    row_map = {
        str(record["row_id"]): record for record in read_jsonl(auto_rows_path)
    } if auto_rows_path.exists() else {}
    view_map = {
        (str(record["row_id"]), str(record["view_id"])): record
        for record in read_jsonl(views_path)
    } if views_path.exists() else {}
    attempts = [attempt_map[key] for key in sorted(attempt_map)]
    selected_rows = [row_map[key] for key in sorted(row_map)]
    views = [view_map[key] for key in sorted(view_map)]
    write_jsonl(attempts_path, attempts)
    if selected_rows:
        write_jsonl(auto_rows_path, selected_rows)
    if views:
        write_jsonl(views_path, views)
    matched = [row for row in selected_rows if row["evaluation_same_label_best_iou"] >= 0.5]
    manifest = {
        "detector_model": args.detector_model,
        "input_rows": len(rows),
        "attempts": len(attempts),
        "selected_rows": len(selected_rows),
        "coverage": len(selected_rows) / len(rows) if rows else None,
        "same_label_iou50_precision_among_selected": (
            len(matched) / len(selected_rows) if selected_rows else None
        ),
        "views": len(views),
        "selection_uses_ground_truth": False,
        "ground_truth_use": "post-selection evaluation diagnostics only",
        "one_prediction_per_image": True,
        "selection": {
            "highest_detector_confidence": True,
            "min_confidence": args.min_confidence,
            "area_fraction": [args.min_area_frac, args.max_area_frac],
        },
        "runtime_seconds": {
            "detector_and_render_pending_rows": detector_seconds,
            "total_current_invocation": time.perf_counter() - run_started,
        },
        "cuda_peak_memory_allocated_mib": peak_memory_mib,
    }
    (out_dir / "automatic_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
