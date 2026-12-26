from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from residual_belief.data.coco_rows import decode_coco_mask


def dilate_mask(mask: np.ndarray, fraction: float = 0.04) -> np.ndarray:
    """Destroy the original contour with size-adaptive dilation."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return mask.astype(bool)
    scale = max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    radius = max(3, int(round(scale * fraction)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def bbox_mask(mask: np.ndarray, padding_fraction: float = 0.05) -> np.ndarray:
    ys, xs = np.where(mask)
    out = np.zeros_like(mask, dtype=bool)
    if len(xs) == 0:
        return out
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    pad_x = int(round((x2 - x1) * padding_fraction))
    pad_y = int(round((y2 - y1) * padding_fraction))
    out[max(0, y1 - pad_y) : min(mask.shape[0], y2 + pad_y), max(0, x1 - pad_x) : min(mask.shape[1], x2 + pad_x)] = True
    return out


def mask_bounds(mask: np.ndarray, padding_fraction: float = 0.0) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    pad_x = int(round((x2 - x1) * padding_fraction))
    pad_y = int(round((y2 - y1) * padding_fraction))
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(mask.shape[1], x2 + pad_x),
        min(mask.shape[0], y2 + pad_y),
    )


def matched_random_mask(
    source_mask: np.ndarray,
    forbidden_mask: np.ndarray,
    row_id: str,
    annotation_id: int,
    effective_mask_fn=None,
    attempts: int = 256,
) -> np.ndarray:
    """Translate an object mask to the globally least-overlapping control location.

    A small number of random positions would, for large edit masks, often return a
    location covering another annotated object.  OpenCV correlation therefore scores
    every feasible placement of the *effective* edit mask.  A stable hash only breaks ties, so
    the selection remains deterministic and independent of model outputs.
    """
    ys, xs = np.where(source_mask)
    if len(xs) == 0:
        return np.zeros_like(source_mask, dtype=bool)
    crop = source_mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    height, width = crop.shape
    if effective_mask_fn is None:
        effective_crop = crop
        source_offset_y = 0
        source_offset_x = 0
    else:
        margin = max(8, int(round(max(height, width) * 0.20)))
        local = np.zeros((height + 2 * margin, width + 2 * margin), dtype=bool)
        local[margin : margin + height, margin : margin + width] = crop
        local_effective = effective_mask_fn(local)
        bounds = mask_bounds(local_effective)
        if bounds is None:
            return np.zeros_like(source_mask, dtype=bool)
        x1, y1, x2, y2 = bounds
        effective_crop = local_effective[y1:y2, x1:x2]
        source_offset_y = margin - y1
        source_offset_x = margin - x1
    effective_height, effective_width = effective_crop.shape
    max_y = source_mask.shape[0] - effective_height
    max_x = source_mask.shape[1] - effective_width
    if max_y < 0 or max_x < 0:
        return np.zeros_like(source_mask, dtype=bool)
    seed_text = f"{row_id}:{annotation_id}:matched-random"
    seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:16], 16)
    overlap_counts = cv2.matchTemplate(
        forbidden_mask.astype(np.float32),
        effective_crop.astype(np.float32),
        cv2.TM_CCORR,
    )
    minimum = float(overlap_counts.min())
    best_positions = np.argwhere(overlap_counts <= minimum + 1e-4)
    top, left = best_positions[seed % len(best_positions)]
    source_top = int(top) + source_offset_y
    source_left = int(left) + source_offset_x
    candidate = np.zeros_like(source_mask, dtype=bool)
    candidate[
        source_top : source_top + height,
        source_left : source_left + width,
    ] = crop
    return candidate


class ErasureEngine:
    def __init__(
        self,
        mode: str,
        dilation_fraction: float = 0.04,
        lama_model_path: str | None = None,
    ):
        if mode not in {"bbox_mean", "telea", "lama", "lama_modelscope"}:
            raise ValueError(f"Unsupported erasure mode: {mode}")
        self.mode = mode
        self.dilation_fraction = dilation_fraction
        self.lama_model_path = lama_model_path
        self._lama = None
        self._lama_modelscope = None

    def _get_lama(self):
        if self._lama is None:
            from simple_lama_inpainting import SimpleLama

            self._lama = SimpleLama()
        return self._lama

    def _get_lama_modelscope(self):
        if self._lama_modelscope is None:
            if not self.lama_model_path:
                raise ValueError("lama_model_path is required for lama_modelscope")
            from modelscope.pipelines import pipeline
            from modelscope.utils.constant import Tasks

            self._lama_modelscope = pipeline(
                Tasks.image_inpainting, model=self.lama_model_path
            )
        return self._lama_modelscope

    def effective_mask(self, mask: np.ndarray) -> np.ndarray:
        if self.mode == "bbox_mean":
            return bbox_mask(mask)
        return dilate_mask(mask, self.dilation_fraction)

    def erase(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        effective = self.effective_mask(mask)
        if not effective.any():
            return image.copy(), effective
        if self.mode == "bbox_mean":
            out = image.copy()
            fill = np.median(image.reshape(-1, 3), axis=0).astype(np.uint8)
            out[effective] = fill
            return out, effective
        if self.mode == "telea":
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            result = cv2.inpaint(bgr, effective.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
            generated = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
            out = image.copy()
            out[effective] = generated[effective]
            return out, effective
        if self.mode == "lama_modelscope":
            from modelscope.outputs import OutputKeys

            result = self._get_lama_modelscope()(
                {
                    "img": Image.fromarray(image),
                    "mask": Image.fromarray(effective.astype(np.uint8) * 255),
                }
            )
            generated = cv2.cvtColor(
                result[OutputKeys.OUTPUT_IMG], cv2.COLOR_BGR2RGB
            )
        else:
            result = self._get_lama()(
                Image.fromarray(image), Image.fromarray(effective.astype(np.uint8) * 255)
            )
            generated = np.asarray(result.convert("RGB"))
        out = image.copy()
        out[effective] = generated[effective]
        return out, effective


def save_rgb(image: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Lossless views make the outside-edit invariance check exact. Re-encoding
    # every view as JPEG would alter pixels outside the intervention and create
    # a second, uncontrolled perturbation.
    Image.fromarray(image.astype(np.uint8)).save(path, compress_level=2)
    return str(path)


def save_mask(mask: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(path, compress_level=2)
    return str(path)


def render_counterfactual_row(
    row: dict[str, Any],
    out_root: Path,
    erasure: ErasureEngine,
    max_residuals: int = 8,
    include_pairs: bool = False,
    max_pairs: int = 10,
) -> list[dict[str, Any]]:
    image = np.asarray(Image.open(row["image_path"]).convert("RGB"))
    height, width = image.shape[:2]
    target_mask = decode_coco_mask(row["target_annotation"], height, width)
    target_erased, effective_target = erasure.erase(image, target_mask)
    row_dir = out_root / row["row_id"]
    target_bounds = mask_bounds(target_mask, padding_fraction=0.10)
    if target_bounds is None:
        target_crop = image.copy()
    else:
        x1, y1, x2, y2 = target_bounds
        target_crop = image[y1:y2, x1:x2].copy()

    all_annotation_mask = effective_target.copy()
    decoded_residuals: list[tuple[dict[str, Any], np.ndarray]] = []
    for ann in row["residual_annotations"]:
        residual_mask = decode_coco_mask(ann, height, width)
        decoded_residuals.append((ann, residual_mask))
        all_annotation_mask |= residual_mask

    target_random_mask = matched_random_mask(
        target_mask,
        all_annotation_mask,
        row["row_id"],
        int(row["target_annotation_id"]),
        effective_mask_fn=erasure.effective_mask,
    )
    target_random_edit, effective_target_random = erasure.erase(image, target_random_mask)
    target_random_overlap = float(
        np.logical_and(effective_target_random, all_annotation_mask).sum()
        / max(1, int(effective_target_random.sum()))
    )

    wrong_candidates: list[tuple[float, float, int, dict[str, Any], np.ndarray]] = []
    target_area = max(1, int(target_mask.sum()))
    for ann, residual_mask in decoded_residuals:
        overlap = float(np.logical_and(target_mask, residual_mask).sum()) / target_area
        area_gap = abs(float(residual_mask.sum()) - target_area) / target_area
        wrong_candidates.append(
            (overlap, area_gap, int(ann["id"]), ann, residual_mask)
        )
    wrong_candidates.sort(key=lambda item: (item[0] > 0, item[0], item[1], item[2]))
    wrong_record: dict[str, Any] | None = None
    if wrong_candidates:
        wrong_overlap, _, _, wrong_ann, wrong_mask = wrong_candidates[0]
        wrong_image, effective_wrong = erasure.erase(image, wrong_mask)
        wrong_record = {
            "view_id": "wrong_object_erased",
            "view_type": "wrong_object_erased",
            "path": save_rgb(wrong_image, row_dir / "wrong_object_erased.png"),
            "mask_path": save_mask(
                effective_wrong, row_dir / "wrong_object_erased_mask.png"
            ),
            "wrong_annotation_id": int(wrong_ann["id"]),
            "wrong_target_overlap_fraction": wrong_overlap,
            "edited_pixels": int(effective_wrong.sum()),
            "source_mask_pixels": int(wrong_mask.sum()),
        }

    records: list[dict[str, Any]] = [
        {
            "view_id": "observed",
            "view_type": "observed",
            "path": save_rgb(image, row_dir / "observed.png"),
            "edited_pixels": 0,
            "source_mask_pixels": 0,
        },
        {
            "view_id": "target_crop",
            "view_type": "target_crop",
            "path": save_rgb(target_crop, row_dir / "target_crop.png"),
            "edited_pixels": 0,
            "source_mask_pixels": int(target_mask.sum()),
        },
        {
            "view_id": "target_erased",
            "view_type": "target_erased",
            "path": save_rgb(target_erased, row_dir / "target_erased.png"),
            "mask_path": save_mask(effective_target, row_dir / "target_erased_mask.png"),
            "edited_pixels": int(effective_target.sum()),
            "source_mask_pixels": int(target_mask.sum()),
        },
        {
            "view_id": "target_matched_random_edit",
            "view_type": "target_matched_random_edit",
            "path": save_rgb(
                target_random_edit, row_dir / "target_matched_random_edit.png"
            ),
            "mask_path": save_mask(
                effective_target_random,
                row_dir / "target_matched_random_edit_mask.png",
            ),
            "edited_pixels": int(effective_target_random.sum()),
            "source_mask_pixels": int(target_random_mask.sum()),
            "control_overlaps_annotated_fraction": target_random_overlap,
            "control_valid_zero_annotation_overlap": bool(
                effective_target_random.any() and target_random_overlap == 0
            ),
        },
    ]
    if wrong_record is not None:
        records.append(wrong_record)
    residuals = sorted(
        row["residual_annotations"],
        key=lambda ann: (-float(ann.get("area", 0)), int(ann["id"])),
    )[:max_residuals]
    category_by_id = {
        int(ann["id"]): category
        for ann, category in zip(row["residual_annotations"], row["residual_object_classes"])
    }
    residual_masks: list[tuple[dict[str, Any], np.ndarray]] = []
    for ann in residuals:
        residual_mask = next(
            mask for candidate, mask in decoded_residuals if int(candidate["id"]) == int(ann["id"])
        )
        residual_masks.append((ann, residual_mask))
        ablated, effective = erasure.erase(target_erased, residual_mask)
        cumulative_effective = np.logical_or(effective_target, effective)
        annotation_id = int(ann["id"])
        category = category_by_id[annotation_id]
        records.append(
            {
                "view_id": f"residual_{annotation_id}",
                "view_type": "residual_ablation",
                "path": save_rgb(ablated, row_dir / f"residual_{annotation_id}.png"),
                "mask_path": save_mask(
                    cumulative_effective,
                    row_dir / f"residual_{annotation_id}_mask.png",
                ),
                "residual_annotation_id": annotation_id,
                "residual_category": category,
                "residual_area": float(ann.get("area", 0)),
                "edited_pixels": int(cumulative_effective.sum()),
                "incremental_edited_pixels": int(effective.sum()),
                "source_mask_pixels": int(residual_mask.sum()),
                "target_overlap_fraction": float(
                    np.logical_and(target_mask, residual_mask).sum()
                    / max(1, int(residual_mask.sum()))
                ),
            }
        )
        random_mask = matched_random_mask(
            residual_mask,
            all_annotation_mask,
            row["row_id"],
            annotation_id,
            effective_mask_fn=erasure.effective_mask,
        )
        random_ablated, random_effective = erasure.erase(target_erased, random_mask)
        random_overlap = float(
            np.logical_and(random_effective, all_annotation_mask).sum()
            / max(1, int(random_effective.sum()))
        )
        cumulative_random_effective = np.logical_or(
            effective_target, random_effective
        )
        records.append(
            {
                "view_id": f"matched_random_{annotation_id}",
                "view_type": "matched_random_ablation",
                "path": save_rgb(
                    random_ablated, row_dir / f"matched_random_{annotation_id}.png"
                ),
                "mask_path": save_mask(
                    cumulative_random_effective,
                    row_dir / f"matched_random_{annotation_id}_mask.png",
                ),
                "matched_residual_annotation_id": annotation_id,
                "residual_category": category,
                "edited_pixels": int(cumulative_random_effective.sum()),
                "incremental_edited_pixels": int(random_effective.sum()),
                "source_mask_pixels": int(random_mask.sum()),
                "control_overlaps_annotated_fraction": random_overlap,
                "control_valid_zero_annotation_overlap": bool(
                    random_effective.any() and random_overlap == 0
                ),
            }
        )

    if include_pairs:
        pair_count = 0
        for left_index, (left_ann, left_mask) in enumerate(residual_masks):
            for right_ann, right_mask in residual_masks[left_index + 1 :]:
                combined = np.logical_or(left_mask, right_mask)
                ablated, effective = erasure.erase(target_erased, combined)
                cumulative_effective = np.logical_or(effective_target, effective)
                left_id, right_id = int(left_ann["id"]), int(right_ann["id"])
                records.append(
                    {
                        "view_id": f"pair_{left_id}_{right_id}",
                        "view_type": "pair_ablation",
                        "path": save_rgb(ablated, row_dir / f"pair_{left_id}_{right_id}.png"),
                        "mask_path": save_mask(
                            cumulative_effective,
                            row_dir / f"pair_{left_id}_{right_id}_mask.png",
                        ),
                        "residual_annotation_ids": [left_id, right_id],
                        "residual_categories": [category_by_id[left_id], category_by_id[right_id]],
                        "edited_pixels": int(cumulative_effective.sum()),
                        "incremental_edited_pixels": int(effective.sum()),
                    }
                )
                pair_count += 1
                if pair_count >= max_pairs:
                    break
            if pair_count >= max_pairs:
                break
    return records
