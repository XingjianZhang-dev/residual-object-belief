from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from residual_belief.data.coco_rows import decode_coco_mask


def _safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text.lower()).strip("_")


def _global_mean_color(image: np.ndarray) -> np.ndarray:
    return np.round(image.reshape(-1, image.shape[-1]).mean(axis=0)).astype(np.uint8)


def _mask_bbox(mask: np.ndarray, padding_frac: float = 0.0) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    pad_x = int(round((x2 - x1) * padding_frac))
    pad_y = int(round((y2 - y1) * padding_frac))
    height, width = mask.shape[:2]
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def fill_bbox_mean(
    image: np.ndarray,
    mask: np.ndarray,
    fill_color: np.ndarray,
    padding_frac: float = 0.05,
) -> np.ndarray:
    out = image.copy()
    bbox = _mask_bbox(mask, padding_frac)
    if bbox is None:
        return out
    x1, y1, x2, y2 = bbox
    out[y1:y2, x1:x2] = fill_color
    return out


def fill_mask(
    image: np.ndarray,
    mask: np.ndarray,
    mode: str = "gray",
    bbox_padding: float = 0.05,
) -> np.ndarray:
    out = image.copy()
    if not mask.any():
        return out
    if mode == "mean":
        fill = _global_mean_color(image)
    elif mode == "blur":
        blurred = np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius=15)))
        out[mask] = blurred[mask]
        return out
    elif mode == "bbox_mean":
        return fill_bbox_mean(image, mask, _global_mean_color(image), bbox_padding)
    else:
        fill = np.array([127, 127, 127], dtype=np.uint8)
    out[mask] = fill
    return out


def fill_erasure(
    image: np.ndarray,
    mask: np.ndarray,
    mode: str,
    bbox_padding: float,
    fill_color: np.ndarray,
) -> np.ndarray:
    if mode == "bbox_mean":
        return fill_bbox_mean(image, mask, fill_color, bbox_padding)
    return fill_mask(image, mask, mode, bbox_padding)


def save_image(array: np.ndarray, path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8)).save(path)
    return str(path)


def render_row_views(
    row: dict[str, Any],
    out_dir: str | Path,
    max_residual_objects: int = 3,
    fill_mode: str = "gray",
    scene_only_residual: bool = True,
    bbox_padding: float = 0.05,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    image = Image.open(row["image_path"]).convert("RGB")
    image_np = np.asarray(image)
    height, width = image_np.shape[:2]
    target_mask = decode_coco_mask(row["target_annotation"], height, width)
    fill_color = _global_mean_color(image_np)

    row_dir = out_dir / row["row_id"]
    row_dir.mkdir(parents=True, exist_ok=True)
    views: dict[str, Any] = {}

    views["observed"] = {
        "view_type": "observed",
        "path": save_image(image_np, row_dir / "observed.jpg"),
    }

    target_erased = fill_erasure(image_np, target_mask, fill_mode, bbox_padding, fill_color)
    views["target_erased"] = {
        "view_type": "target_erased",
        "path": save_image(target_erased, row_dir / "target_erased.jpg"),
    }

    target_only_fill_mode = "mean" if fill_mode == "bbox_mean" else fill_mode
    target_only = fill_mask(image_np, ~target_mask, target_only_fill_mode, bbox_padding)
    views["target_only"] = {
        "view_type": "target_only",
        "path": save_image(target_only, row_dir / "target_only.jpg"),
    }

    residuals = sorted(
        row["residual_annotations"],
        key=lambda ann: (-float(ann.get("area", 0)), int(ann["id"])),
    )[:max_residual_objects]
    category_names = {
        ann["id"]: cls
        for ann, cls in zip(row["residual_annotations"], row["residual_object_classes"])
    }

    scene_mask = target_mask.copy()
    for idx, residual_ann in enumerate(residuals, start=1):
        residual_mask = decode_coco_mask(residual_ann, height, width)
        scene_mask = scene_mask | residual_mask
        ablated = fill_erasure(target_erased, residual_mask, fill_mode, bbox_padding, fill_color)
        residual_category = category_names.get(residual_ann["id"], str(residual_ann["category_id"]))
        view_key = f"residual_object_ablated_{idx}"
        views[view_key] = {
            "view_type": "residual_object_ablated",
            "path": save_image(
                ablated,
                row_dir / f"{view_key}_{_safe_name(residual_category)}_{residual_ann['id']}.jpg",
            ),
            "residual_annotation_id": residual_ann["id"],
            "residual_category_id": residual_ann["category_id"],
            "residual_category": residual_category,
            "residual_area": float(residual_ann.get("area", 0)),
        }

    if scene_only_residual:
        for residual_ann in row["residual_annotations"]:
            scene_mask = scene_mask | decode_coco_mask(residual_ann, height, width)
        scene = fill_erasure(image_np, scene_mask, fill_mode, bbox_padding, fill_color)
        views["scene_only_residual"] = {
            "view_type": "scene_only_residual",
            "path": save_image(scene, row_dir / "scene_only_residual.jpg"),
        }

    rendered = dict(row)
    rendered["views"] = views
    rendered["fill_mode"] = fill_mode
    rendered["bbox_padding"] = bbox_padding
    return rendered


def residual_category_map(row: dict[str, Any]) -> dict[int, str]:
    return {
        int(ann["id"]): cls
        for ann, cls in zip(row["residual_annotations"], row["residual_object_classes"])
    }


def sorted_residuals(row: dict[str, Any], max_objects: int | None = None) -> list[dict[str, Any]]:
    residuals = sorted(
        row["residual_annotations"],
        key=lambda ann: (-float(ann.get("area", 0)), int(ann["id"])),
    )
    return residuals if max_objects is None else residuals[:max_objects]


def render_wrong_erasure_view(
    row: dict[str, Any],
    out_dir: str | Path,
    fill_mode: str = "gray",
    bbox_padding: float = 0.05,
) -> dict[str, Any] | None:
    out_dir = Path(out_dir)
    image = Image.open(row["image_path"]).convert("RGB")
    image_np = np.asarray(image)
    fill_color = _global_mean_color(image_np)
    height, width = image_np.shape[:2]
    target_mask = decode_coco_mask(row["target_annotation"], height, width)
    residual_candidates = []
    for residual_ann in sorted_residuals(row):
        residual_mask = decode_coco_mask(residual_ann, height, width)
        overlap = int(np.logical_and(target_mask, residual_mask).sum())
        area_gap = abs(float(residual_ann.get("area", 0)) - float(row.get("target_area", 0)))
        residual_candidates.append((overlap > 0, area_gap, -float(residual_ann.get("area", 0)), residual_ann, residual_mask))
    if not residual_candidates:
        return None
    residual_candidates.sort(key=lambda item: (item[0], item[1], item[2], int(item[3]["id"])))
    overlaps_target, _, _, residual_ann, residual_mask = residual_candidates[0]
    erased = fill_erasure(image_np, residual_mask, fill_mode, bbox_padding, fill_color)
    category_names = residual_category_map(row)
    residual_category = category_names.get(
        int(residual_ann["id"]), str(residual_ann["category_id"])
    )
    row_dir = out_dir / row["row_id"]
    view_key = "wrong_erasure_residual_1"
    return {
        "view_key": view_key,
        "view": {
            "view_type": "wrong_erasure",
            "path": save_image(
                erased,
                row_dir / f"{view_key}_{_safe_name(residual_category)}_{residual_ann['id']}.jpg",
            ),
            "residual_annotation_id": residual_ann["id"],
            "residual_category_id": residual_ann["category_id"],
            "residual_category": residual_category,
            "residual_area": float(residual_ann.get("area", 0)),
            "overlaps_target_mask": bool(overlaps_target),
            "selection_rule": "non_overlapping_area_matched_residual",
            "bbox_padding": bbox_padding,
        },
    }


def render_deep_residual_ablation_views(
    row: dict[str, Any],
    out_dir: str | Path,
    max_objects: int = 8,
    fill_mode: str = "gray",
    bbox_padding: float = 0.05,
) -> dict[str, dict[str, Any]]:
    out_dir = Path(out_dir)
    image = Image.open(row["image_path"]).convert("RGB")
    image_np = np.asarray(image)
    height, width = image_np.shape[:2]
    target_mask = decode_coco_mask(row["target_annotation"], height, width)
    fill_color = _global_mean_color(image_np)
    target_erased = fill_erasure(image_np, target_mask, fill_mode, bbox_padding, fill_color)
    category_names = residual_category_map(row)
    row_dir = out_dir / row["row_id"]

    views: dict[str, dict[str, Any]] = {}
    for idx, residual_ann in enumerate(sorted_residuals(row, max_objects=max_objects), start=1):
        residual_mask = decode_coco_mask(residual_ann, height, width)
        ablated = fill_erasure(target_erased, residual_mask, fill_mode, bbox_padding, fill_color)
        residual_category = category_names.get(
            int(residual_ann["id"]), str(residual_ann["category_id"])
        )
        view_key = f"driver_deep_residual_object_ablated_{idx}"
        views[view_key] = {
            "view_type": "driver_deep_residual_object_ablated",
            "path": save_image(
                ablated,
                row_dir / f"{view_key}_{_safe_name(residual_category)}_{residual_ann['id']}.jpg",
            ),
            "residual_annotation_id": residual_ann["id"],
            "residual_category_id": residual_ann["category_id"],
            "residual_category": residual_category,
            "residual_area": float(residual_ann.get("area", 0)),
            "bbox_padding": bbox_padding,
        }
    return views
