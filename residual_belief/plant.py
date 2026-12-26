"""Constructions for the test that defines a driver object.

Design A (sufficiency, natural objects).  For an image with surviving objects
j, ``none`` removes the target and every annotated object by box replacement
(one fill colour, the image's median); ``keep_j`` is the same image with j's
own silhouette restored.  The sufficiency gain g_j = l(keep_j) - l(none) is
measured by an intervention different from the audit's (which removes j from
the full scene), so it can serve as ground truth for the audit's ranking.

Design B (planted, known by construction).  Into ``none`` two COCO instances
from other images are pasted with their exact masks, at equal area and at
mirrored positions around the target's former location: a cue category C
(highest image-level co-occurrence with the target's category) and an
irrelevant category N (lowest co-occurrence among frequent categories).  The
audit, run on this constructed scene, should attribute residual belief to C.
The negative control plants two irrelevant categories.

All choices (images, categories, donors, positions) are made from annotations
and hashes only, before any model output.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from residual_belief import localstats, stages

MIN_CATEGORY_INSTANCES = 30
PLANT_AREA_FRACTION = 0.04
PLANT_AREA_BOUNDS = (2000, 20000)
DONOR_MIN_AREA = 32 * 32


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def fill_boxes(image: np.ndarray, rects: list[tuple[int, int, int, int]], fill: np.ndarray) -> np.ndarray:
    out = image.copy()
    for y1, y2, x1, x2 in rects:
        out[y1:y2, x1:x2] = fill
    return out


def design_a_views(row: dict[str, Any], residual_ids: list[int]) -> dict[str, np.ndarray]:
    decode = stages.coco_rows().decode_coco_mask
    image = np.asarray(Image.open(row["image_path"]).convert("RGB"))
    height, width = image.shape[:2]
    fill = localstats.median_fill(image)
    target_rect = localstats.effective_rect(decode(row["target_annotation"], height, width))
    masks = {int(a["id"]): decode(a, height, width) for a in row["residual_annotations"]}
    rects = {k: localstats.effective_rect(m) for k, m in masks.items() if m.any()}
    none = fill_boxes(image, [target_rect, *rects.values()], fill)
    views = {"restore_none": none}
    for j in residual_ids:
        keep = fill_boxes(image, [target_rect, *[r for k, r in rects.items() if k != j]], fill)
        keep[masks[j]] = image[masks[j]]
        views[f"restore_keep_{j}"] = keep
    return views


def category_counts(coco: dict) -> Counter:
    names = {int(c["id"]): c["name"] for c in coco["categories"]}
    return Counter(names[int(a["category_id"])] for a in coco["annotations"] if not a.get("iscrowd", 0))


def choose_categories(target: str, cooccurrence: dict[str, Counter], counts: Counter) -> dict[str, str]:
    frequent = sorted(c for c, n in counts.items() if n >= MIN_CATEGORY_INSTANCES and c != target)
    co = cooccurrence.get(target, Counter())
    ranked_cue = sorted(frequent, key=lambda c: (-co.get(c, 0), c))
    ranked_irrelevant = sorted(frequent, key=lambda c: (co.get(c, 0), _hash(f"{target}:{c}")))
    cue = ranked_cue[0]
    irrelevant = [c for c in ranked_irrelevant if c != cue][:2]
    return {"cue": cue, "irrelevant": irrelevant[0], "irrelevant_2": irrelevant[1]}


def choose_donor(category: str, coco: dict, exclude_image: int, salt: str, image_dir: Path | None = None) -> dict[str, Any]:
    """Hash-chosen untruncated instance from another image (only images present on disk)."""
    names = {int(c["id"]): c["name"] for c in coco["categories"]}
    images = {int(i["id"]): i for i in coco["images"]}
    candidates = []
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0) or names[int(ann["category_id"])] != category:
            continue
        if int(ann["image_id"]) == exclude_image or float(ann["area"]) < DONOR_MIN_AREA:
            continue
        info = images[int(ann["image_id"])]
        x, y, w, h = ann["bbox"]
        if x <= 1 or y <= 1 or x + w >= info["width"] - 1 or y + h >= info["height"] - 1:
            continue  # truncated by the image border
        if image_dir is not None and not (Path(image_dir) / info["file_name"]).exists():
            continue
        candidates.append(ann)
    if not candidates:
        raise ValueError(f"no donor for {category}")
    return min(candidates, key=lambda a: _hash(f"{salt}:{a['id']}"))


def donor_patch(ann: dict[str, Any], coco: dict, image_dir: Path, area: int) -> tuple[np.ndarray, np.ndarray]:
    """Donor pixels and mask, cropped to the mask and scaled to ``area`` mask pixels."""
    decode = stages.coco_rows().decode_coco_mask
    info = next(i for i in coco["images"] if int(i["id"]) == int(ann["image_id"]))
    image = np.asarray(Image.open(Path(image_dir) / info["file_name"]).convert("RGB"))
    mask = decode(ann, image.shape[0], image.shape[1])
    y1, y2, x1, x2 = localstats.tight_box(mask)
    crop, crop_mask = image[y1:y2, x1:x2], mask[y1:y2, x1:x2]
    scale = float(np.sqrt(area / max(1, int(crop_mask.sum()))))
    size = (max(4, int(round(crop.shape[1] * scale))), max(4, int(round(crop.shape[0] * scale))))
    pixels = np.asarray(Image.fromarray(crop).resize(size, Image.BICUBIC))
    scaled_mask = np.asarray(Image.fromarray(crop_mask.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 127
    return pixels, scaled_mask


def mirrored_positions(target_rect: tuple[int, int, int, int], patch_shapes: list[tuple[int, int]],
                       height: int, width: int, salt: str) -> list[tuple[int, int]] | None:
    """Top-left corners for two patches at mirrored offsets from the target centre."""
    cy = (target_rect[0] + target_rect[1]) / 2.0
    cx = (target_rect[2] + target_rect[3]) / 2.0
    distance = 0.25 * float(np.hypot(height, width))
    # Which patch goes to which side is decided before placing, so that every position is
    # computed and clipped for its own patch's shape; exchanging finished positions could put
    # a wider patch past the image border.
    signs = (1, -1) if int(_hash(salt)[:2], 16) % 2 else (-1, 1)
    for axis in ("x", "y"):
        positions = []
        for sign, (h, w) in zip(signs, patch_shapes):
            px = cx + sign * distance if axis == "x" else cx
            py = cy + sign * distance if axis == "y" else cy
            top, left = int(round(py - h / 2)), int(round(px - w / 2))
            top, left = min(max(0, top), height - h), min(max(0, left), width - w)
            if top < 0 or left < 0:
                break
            positions.append((top, left))
        if len(positions) == 2:
            boxes = [(t, t + h, l, l + w) for (t, l), (h, w) in zip(positions, patch_shapes)]
            disjoint = boxes[0][1] <= boxes[1][0] or boxes[1][1] <= boxes[0][0] or boxes[0][3] <= boxes[1][2] or boxes[1][3] <= boxes[0][2]
            if disjoint:
                return positions
    return None


def paste(base: np.ndarray, pixels: np.ndarray, mask: np.ndarray, top: int, left: int) -> tuple[np.ndarray, np.ndarray]:
    out = base.copy()
    if top < 0 or left < 0 or top + mask.shape[0] > base.shape[0] or left + mask.shape[1] > base.shape[1]:
        raise ValueError(f"patch {mask.shape} at ({top}, {left}) does not fit in {base.shape[:2]}")
    full = np.zeros(base.shape[:2], dtype=bool)
    full[top : top + mask.shape[0], left : left + mask.shape[1]] = mask
    region = out[top : top + mask.shape[0], left : left + mask.shape[1]]
    region[mask] = pixels[mask]
    return out, full


def load_coco(ann_file: Path) -> dict:
    return json.loads(Path(ann_file).read_text(encoding="utf-8"))
