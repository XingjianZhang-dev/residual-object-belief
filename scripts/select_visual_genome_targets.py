#!/usr/bin/env python3
"""Select the Visual Genome subset of the attribution stage.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image


COCO_CATEGORIES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

ALIASES = {
    "people": "person", "person": "person", "persons": "person", "man": "person",
    "men": "person", "woman": "person", "women": "person", "boy": "person",
    "boys": "person", "girl": "person", "girls": "person", "child": "person",
    "children": "person", "kid": "person", "kids": "person", "bike": "bicycle",
    "bikes": "bicycle", "motorbike": "motorcycle", "motorbikes": "motorcycle",
    "plane": "airplane", "planes": "airplane", "aeroplane": "airplane",
    "sofa": "couch", "sofas": "couch", "television": "tv", "televisions": "tv",
    "tv monitor": "tv", "mobile phone": "cell phone", "mobile phones": "cell phone",
    "phone": "cell phone", "phones": "cell phone", "cellphone": "cell phone",
    "cellphones": "cell phone", "table": "dining table", "tables": "dining table",
    "plant": "potted plant", "plants": "potted plant", "fridge": "refrigerator",
    "fridges": "refrigerator", "traffic lights": "traffic light",
    "fire hydrants": "fire hydrant", "stop signs": "stop sign",
    "parking meters": "parking meter", "sports balls": "sports ball",
    "baseball bats": "baseball bat", "baseball gloves": "baseball glove",
    "tennis rackets": "tennis racket", "wine glasses": "wine glass",
    "hot dogs": "hot dog", "teddy bears": "teddy bear", "hair dryers": "hair drier",
    "hair driers": "hair drier",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--vg-image-data-zip", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--min-target-area", type=float, default=1200.0)
    parser.add_argument("--min-target-area-frac", type=float, default=0.002)
    return parser.parse_args()


def plural_variants(category: str) -> set[str]:
    variants = {category}
    if category.endswith("y") and not category.endswith(("ay", "ey", "oy")):
        variants.add(category[:-1] + "ies")
    elif category.endswith(("s", "x", "ch", "sh")):
        variants.add(category + "es")
    else:
        variants.add(category + "s")
    return variants


TERM_TO_CATEGORY: dict[str, str] = dict(ALIASES)
for _category in COCO_CATEGORIES:
    for _variant in plural_variants(_category):
        TERM_TO_CATEGORY.setdefault(_variant, _category)


def map_phrase(phrase: Any) -> tuple[str | None, str | None]:
    text = re.sub(r"[^a-z0-9 ]+", " ", str(phrase).lower())
    text = re.sub(r"\s+", " ", text).strip()
    matches: list[tuple[int, int, str, str]] = []
    for term, category in TERM_TO_CATEGORY.items():
        match = re.search(r"(?<![a-z])" + re.escape(term) + r"(?![a-z])", text)
        if match:
            matches.append((match.start(), -len(term), category, term))
    if not matches:
        return None, None
    _, _, category, term = min(matches)
    return category, term


def load_vg_metadata(path: Path) -> dict[int, dict[str, Any]]:
    with zipfile.ZipFile(path) as archive:
        json_names = [name for name in archive.namelist() if name.endswith(".json")]
        if not json_names:
            raise ValueError(f"No JSON file in {path}")
        with archive.open(json_names[0]) as handle:
            records = json.load(handle)
    return {int(record["image_id"]): record for record in records}


def bbox_polygon(x: int, y: int, width: int, height: int) -> list[list[float]]:
    return [[
        float(x), float(y), float(x + width), float(y),
        float(x + width), float(y + height), float(x), float(y + height),
    ]]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    metadata = load_vg_metadata(args.vg_image_data_zip)
    frame = pd.read_parquet(args.parquet)
    candidates: list[dict[str, Any]] = []
    audit = {
        "source_groups": int(len(frame)),
        "missing_images": 0,
        "coco_overlap_excluded": 0,
        "insufficient_mapped_boxes": 0,
        "no_unique_target": 0,
        "small_target": 0,
    }
    for _, group in frame.iterrows():
        raw_boxes = [group[str(index)] for index in range(4)]
        image_ids = {int(box["image"]) for box in raw_boxes if box is not None}
        if len(image_ids) != 1:
            continue
        image_id = image_ids.pop()
        vg_meta = metadata.get(image_id)
        if not vg_meta:
            continue
        if vg_meta.get("coco_id") not in (None, "", -1):
            audit["coco_overlap_excluded"] += 1
            continue
        image_path = args.image_dir / f"{image_id}.jpg"
        if not image_path.exists():
            audit["missing_images"] += 1
            continue
        with Image.open(image_path) as image:
            image_width, image_height = image.size
        boxes = []
        for box_index, box in enumerate(raw_boxes):
            category, matched_term = map_phrase(box["phrase"])
            if category is None:
                continue
            x = max(0, min(int(box["x"]), image_width - 1))
            y = max(0, min(int(box["y"]), image_height - 1))
            width = max(1, min(int(box["width"]), image_width - x))
            height = max(1, min(int(box["height"]), image_height - y))
            boxes.append({
                "id": image_id * 10 + box_index,
                "source_box_id": int(box["id"]),
                "category": category,
                "matched_term": matched_term,
                "source_phrase": str(box["phrase"]),
                "source_instruction": str(box["instruction"]),
                "x": x, "y": y, "width": width, "height": height,
                "area": float(width * height),
            })
        if len(boxes) < 2:
            audit["insufficient_mapped_boxes"] += 1
            continue
        counts: dict[str, int] = {}
        for box in boxes:
            counts[box["category"]] = counts.get(box["category"], 0) + 1
        eligible = [box for box in boxes if counts[box["category"]] == 1]
        if not eligible:
            audit["no_unique_target"] += 1
            continue
        eligible = [
            box for box in eligible
            if box["area"] >= args.min_target_area
            and box["area"] / (image_width * image_height) >= args.min_target_area_frac
        ]
        if not eligible:
            audit["small_target"] += 1
            continue
        target = eligible[rng.randrange(len(eligible))]
        candidates.append({
            "row_id": f"abcvg_{image_id}_{target['id']}",
            "image_id": image_id,
            "image_path": str(image_path),
            "file_name": image_path.name,
            "width": image_width,
            "height": image_height,
            "target_annotation_id": target["id"],
            "target_category": target["category"],
            "target_area": target["area"],
            "target_area_frac": target["area"] / (image_width * image_height),
            "same_class_duplicate": False,
            "object_count": len(boxes),
            "residual_object_classes": [
                box["category"] for box in boxes if box["id"] != target["id"]
            ],
            "selection_outcome_blind": True,
            "selection_seed": args.seed,
            "split": "abc_visual_genome_external_coco_disjoint",
            "source_boxes": boxes,
        })
    rng.shuffle(candidates)
    selected = candidates[: args.max_rows]
    category_names = sorted({box["category"] for row in selected for box in row["source_boxes"]})
    category_ids = {name: index + 1 for index, name in enumerate(category_names)}
    images = []
    annotations = []
    rows = []
    for row in selected:
        images.append({
            "id": row["image_id"], "file_name": row["file_name"],
            "width": row["width"], "height": row["height"], "source": "ABC-VG-Instruct",
        })
        for box in row["source_boxes"]:
            annotations.append({
                "id": box["id"], "image_id": row["image_id"],
                "category_id": category_ids[box["category"]],
                "bbox": [box["x"], box["y"], box["width"], box["height"]],
                "segmentation": bbox_polygon(box["x"], box["y"], box["width"], box["height"]),
                "area": box["area"], "iscrowd": 0,
                "source_box_id": box["source_box_id"],
                "source_phrase": box["source_phrase"],
                "source_instruction": box["source_instruction"],
            })
        rows.append({key: value for key, value in row.items() if key != "source_boxes"})
    coco_like = {
        "info": {
            "description": "Outcome-blind, COCO-disjoint ABC Visual Genome subset",
            "selection_seed": args.seed,
        },
        "licenses": [], "images": images, "annotations": annotations,
        "categories": [{"id": category_ids[name], "name": name} for name in category_names],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / f"abc_vg_rows_{len(rows)}.jsonl", rows)
    (args.out_dir / "instances_abc_vg_bbox.json").write_text(
        json.dumps(coco_like, ensure_ascii=False), encoding="utf-8"
    )
    audit.update({
        "eligible_candidates": len(candidates), "selected_rows": len(rows),
        "selection_uses_model_outputs": False, "coco_overlap_rule": "vg_image_data.coco_id is null",
        "source_localization_boxes_per_group": 4,
        "mapped_category_vocabulary": "COCO-80 aliases",
        "seed": args.seed,
    })
    (args.out_dir / "abc_vg_subset_manifest.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))
    return 0 if len(rows) >= min(args.max_rows, 100) else 1


if __name__ == "__main__":
    raise SystemExit(main())
