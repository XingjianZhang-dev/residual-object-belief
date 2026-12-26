"""Cohorts and outcome-blind subsets.

``load_rows`` mirrors the function of the same name in ``scripts/measure_target_removal.py`` and
``scripts/attribute_object_removal.py``, so that steps which need no model, such as the placement of controls,
do not import torch.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from residual_belief import stages
from residual_belief.io import read_jsonl


def load_rows(
    metadata_path: Path, ann_path: Path, image_dir: Path, limit: int | None
) -> list[dict[str, Any]]:
    decode_coco_mask = stages.coco_rows().decode_coco_mask
    metadata = read_jsonl(metadata_path)
    if limit is not None:
        metadata = metadata[:limit]
    coco = json.loads(Path(ann_path).read_text(encoding="utf-8"))
    images = {int(image["id"]): image for image in coco["images"]}
    categories = {int(category["id"]): category["name"] for category in coco["categories"]}
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_id: dict[int, dict[str, Any]] = {}
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        by_image[int(ann["image_id"])].append(ann)
        by_id[int(ann["id"])] = ann
    rows: list[dict[str, Any]] = []
    for meta in metadata:
        image_id = int(meta["image_id"])
        target_id = int(meta["target_annotation_id"])
        image = images[image_id]
        target = by_id[target_id]
        height, width = int(image["height"]), int(image["width"])
        residuals = []
        residual_categories = []
        for ann in by_image[image_id]:
            if int(ann["id"]) == target_id:
                continue
            try:
                if not decode_coco_mask(ann, height, width).any():
                    continue
            except Exception:
                continue
            residuals.append(ann)
            residual_categories.append(categories[int(ann["category_id"])])
        row = dict(meta)
        row.update(
            {
                "image_path": str(Path(image_dir) / image["file_name"]),
                "height": height,
                "width": width,
                "target_annotation": target,
                "residual_annotations": residuals,
                "residual_object_classes": residual_categories,
            }
        )
        rows.append(row)
    return rows


def hash_rank(ids: list[str], salt: str) -> list[str]:
    """Order ids by SHA-256 of ``salt:id``; independent of any model output."""
    return sorted(ids, key=lambda value: hashlib.sha256(f"{salt}:{value}".encode()).hexdigest())


def top_residuals(row: dict[str, Any], max_residuals: int) -> list[dict[str, Any]]:
    """The surviving objects the reference renderers ablate, in their order."""
    return sorted(
        row["residual_annotations"],
        key=lambda ann: (-float(ann.get("area", 0)), int(ann["id"])),
    )[:max_residuals]


def write_id_list(path: Path, ids: list[str], header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(f"# {line}\n" for line in header.strip().splitlines()) + "".join(f"{i}\n" for i in ids)
    path.write_text(text, encoding="utf-8")


def read_id_list(path: Path) -> list[str]:
    return [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
