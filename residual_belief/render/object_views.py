from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable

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


def matched_random_mask(
    source_mask: np.ndarray,
    forbidden_mask: np.ndarray,
    row_id: str,
    annotation_id: int,
    attempts: int = 256,
    effective_transform: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Translate an object's exact silhouette to an outcome-blind control location."""
    ys, xs = np.where(source_mask)
    if len(xs) == 0:
        return np.zeros_like(source_mask, dtype=bool)
    crop = source_mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    height, width = crop.shape
    max_y = source_mask.shape[0] - height
    max_x = source_mask.shape[1] - width
    if max_y < 0 or max_x < 0:
        return np.zeros_like(source_mask, dtype=bool)
    seed_text = f"{row_id}:{annotation_id}:matched-random"
    seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(seed)
    best: tuple[float, np.ndarray] | None = None
    for _ in range(attempts):
        top = int(rng.integers(0, max_y + 1))
        left = int(rng.integers(0, max_x + 1))
        candidate = np.zeros_like(source_mask, dtype=bool)
        candidate[top : top + height, left : left + width] = crop
        effective_candidate = (
            effective_transform(candidate) if effective_transform else candidate
        )
        overlap = float(np.logical_and(effective_candidate, forbidden_mask).sum()) / max(
            1, int(effective_candidate.sum())
        )
        if best is None or overlap < best[0]:
            best = (overlap, candidate)
        if overlap == 0:
            break
    return best[1] if best is not None else np.zeros_like(source_mask, dtype=bool)


def relative_geometry(mask: np.ndarray, target_mask: np.ndarray) -> dict[str, float]:
    """Outcome-independent size and spatial features for mechanism analysis."""
    ys, xs = np.where(mask)
    target_ys, target_xs = np.where(target_mask)
    height, width = mask.shape
    if not len(xs) or not len(target_xs):
        return {
            "mask_area_frac": 0.0,
            "target_center_distance_norm": float("nan"),
            "target_bbox_gap_norm": float("nan"),
        }
    center = np.array([xs.mean(), ys.mean()])
    target_center = np.array([target_xs.mean(), target_ys.mean()])
    diagonal = max(1.0, float(np.hypot(width, height)))
    center_distance = float(np.linalg.norm(center - target_center) / diagonal)
    x_gap = max(0, int(target_xs.min()) - int(xs.max()), int(xs.min()) - int(target_xs.max()))
    y_gap = max(0, int(target_ys.min()) - int(ys.max()), int(ys.min()) - int(target_ys.max()))
    bbox_gap = float(np.hypot(x_gap, y_gap) / diagonal)
    return {
        "mask_area_frac": float(mask.sum() / (height * width)),
        "target_center_distance_norm": center_distance,
        "target_bbox_gap_norm": bbox_gap,
    }


class ErasureEngine:
    def __init__(
        self,
        mode: str,
        dilation_fraction: float = 0.04,
        lama_model_path: str | Path | None = None,
    ):
        if mode not in {"bbox_mean", "telea", "lama"}:
            raise ValueError(f"Unsupported erasure mode: {mode}")
        self.mode = mode
        self.dilation_fraction = dilation_fraction
        self.lama_model_path = str(lama_model_path) if lama_model_path else None
        self._lama = None

    def _get_lama(self):
        if self._lama is None:
            if not self.lama_model_path:
                raise ValueError("--lama-model-path is required for ModelScope LaMa")
            from modelscope.pipelines import pipeline
            from modelscope.utils.constant import Tasks

            self._lama = pipeline(
                Tasks.image_inpainting,
                model=self.lama_model_path,
            )
        return self._lama

    def effective_mask(self, mask: np.ndarray) -> np.ndarray:
        if self.mode == "bbox_mean":
            return bbox_mask(mask)
        return dilate_mask(mask, self.dilation_fraction)

    def erase(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        effective = self.effective_mask(mask)
        return self.erase_effective(image, effective)

    def erase_effective(
        self, image: np.ndarray, effective_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Erase an already transformed mask without applying geometry twice."""
        effective = effective_mask.astype(bool)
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
            return cv2.cvtColor(result, cv2.COLOR_BGR2RGB), effective
        result = self._get_lama()(
            {
                "img": Image.fromarray(image),
                "mask": Image.fromarray(effective.astype(np.uint8) * 255),
            }
        )
        # ModelScope's official image-inpainting pipeline returns uint8 BGR.
        from modelscope.outputs import OutputKeys

        bgr = result[OutputKeys.OUTPUT_IMG]
        return cv2.cvtColor(np.asarray(bgr), cv2.COLOR_BGR2RGB), effective


def save_rgb(image: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image.astype(np.uint8)).save(path, quality=95)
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
    records: list[dict[str, Any]] = [
        {
            "view_id": "observed",
            "view_type": "observed",
            "path": save_rgb(image, row_dir / "observed.jpg"),
            "edited_pixels": 0,
        },
        {
            "view_id": "target_erased",
            "view_type": "target_erased",
            "path": save_rgb(target_erased, row_dir / "target_erased.jpg"),
            "edited_pixels": int(effective_target.sum()),
        },
    ]
    residuals = sorted(
        row["residual_annotations"],
        key=lambda ann: (-float(ann.get("area", 0)), int(ann["id"])),
    )[:max_residuals]
    category_by_id = {
        int(ann["id"]): category
        for ann, category in zip(row["residual_annotations"], row["residual_object_classes"])
    }
    all_annotation_mask = effective_target.copy()
    residual_masks: list[tuple[dict[str, Any], np.ndarray]] = []
    for ann in row["residual_annotations"]:
        all_annotation_mask |= erasure.effective_mask(
            decode_coco_mask(ann, height, width)
        )
    for ann in residuals:
        residual_mask = decode_coco_mask(ann, height, width)
        residual_geometry = relative_geometry(residual_mask, target_mask)
        residual_masks.append((ann, residual_mask))
        ablated, effective = erasure.erase(target_erased, residual_mask)
        annotation_id = int(ann["id"])
        category = category_by_id[annotation_id]
        records.append(
            {
                "view_id": f"residual_{annotation_id}",
                "view_type": "residual_ablation",
                "path": save_rgb(ablated, row_dir / f"residual_{annotation_id}.jpg"),
                "residual_annotation_id": annotation_id,
                "residual_category": category,
                "residual_area": float(ann.get("area", 0)),
                "edited_pixels": int(effective.sum()),
                **residual_geometry,
            }
        )
        observed_ablated, observed_effective = erasure.erase(image, residual_mask)
        records.append(
            {
                "view_id": f"observed_residual_{annotation_id}",
                "view_type": "observed_residual_ablation",
                "path": save_rgb(
                    observed_ablated, row_dir / f"observed_residual_{annotation_id}.jpg"
                ),
                "residual_annotation_id": annotation_id,
                "residual_category": category,
                "residual_area": float(ann.get("area", 0)),
                "edited_pixels": int(observed_effective.sum()),
                **residual_geometry,
            }
        )
        random_mask = matched_random_mask(
            residual_mask,
            all_annotation_mask,
            row["row_id"],
            annotation_id,
            effective_transform=erasure.effective_mask,
        )
        random_ablated, random_effective = erasure.erase(target_erased, random_mask)
        random_geometry = relative_geometry(random_mask, target_mask)
        forbidden_overlap = float(
            np.logical_and(random_effective, all_annotation_mask).sum()
            / max(1, int(random_effective.sum()))
        )
        records.append(
            {
                "view_id": f"matched_random_{annotation_id}",
                "view_type": "matched_random_ablation",
                "path": save_rgb(
                    random_ablated, row_dir / f"matched_random_{annotation_id}.jpg"
                ),
                "matched_residual_annotation_id": annotation_id,
                "residual_category": category,
                "edited_pixels": int(random_effective.sum()),
                "forbidden_overlap_frac": forbidden_overlap,
                "matched_control_valid": forbidden_overlap <= 1e-12,
                **random_geometry,
            }
        )

    if include_pairs:
        pair_count = 0
        for left_index, (left_ann, left_mask) in enumerate(residual_masks):
            for right_ann, right_mask in residual_masks[left_index + 1 :]:
                # Build the pair from the exact union of the two single-edit
                # regions.  Applying bbox_mask to the union would create one
                # enclosing rectangle and erase unassigned pixels between the
                # objects, confounding interaction with extra edit area.
                left_effective = erasure.effective_mask(left_mask)
                right_effective = erasure.effective_mask(right_mask)
                combined_effective = np.logical_or(left_effective, right_effective)
                ablated, effective = erasure.erase_effective(
                    target_erased, combined_effective
                )
                left_id, right_id = int(left_ann["id"]), int(right_ann["id"])
                overlap_pixels = int(
                    np.logical_and(left_effective, right_effective).sum()
                )
                records.append(
                    {
                        "view_id": f"pair_{left_id}_{right_id}",
                        "view_type": "pair_ablation",
                        "path": save_rgb(ablated, row_dir / f"pair_{left_id}_{right_id}.jpg"),
                        "residual_annotation_ids": [left_id, right_id],
                        "residual_categories": [category_by_id[left_id], category_by_id[right_id]],
                        "edited_pixels": int(effective.sum()),
                        "left_effective_pixels": int(left_effective.sum()),
                        "right_effective_pixels": int(right_effective.sum()),
                        "pair_effective_overlap_pixels": overlap_pixels,
                        "pair_effective_mask_construction": (
                            "union_of_individual_effective_masks"
                        ),
                    }
                )
                pair_seed_id = int(
                    hashlib.sha256(
                        f"{left_id}:{right_id}:pair-rigid-control".encode()
                    ).hexdigest()[:16],
                    16,
                )
                # Translate the complete effective union as a rigid shape.
                # This preserves component size, separation, overlap, and the
                # exact total pixel count while changing only its image location.
                combined_random = matched_random_mask(
                    combined_effective,
                    all_annotation_mask,
                    row["row_id"],
                    pair_seed_id,
                    effective_transform=None,
                )
                pair_random_ablated, pair_random_effective = erasure.erase_effective(
                    target_erased, combined_random
                )
                pair_random_overlap = float(
                    np.logical_and(pair_random_effective, all_annotation_mask).sum()
                    / max(1, int(pair_random_effective.sum()))
                )
                records.append(
                    {
                        "view_id": f"pair_matched_random_{left_id}_{right_id}",
                        "view_type": "pair_matched_random_ablation",
                        "path": save_rgb(
                            pair_random_ablated,
                            row_dir / f"pair_matched_random_{left_id}_{right_id}.jpg",
                        ),
                        "matched_residual_annotation_ids": [left_id, right_id],
                        "residual_categories": [
                            category_by_id[left_id],
                            category_by_id[right_id],
                        ],
                        "edited_pixels": int(pair_random_effective.sum()),
                        "left_effective_pixels": int(left_effective.sum()),
                        "right_effective_pixels": int(right_effective.sum()),
                        "pair_effective_overlap_pixels": overlap_pixels,
                        "forbidden_overlap_frac": pair_random_overlap,
                        "matched_control_valid": pair_random_overlap <= 1e-12,
                        "pair_effective_mask_construction": (
                            "rigid_translation_of_pair_effective_union"
                        ),
                    }
                )
                pair_count += 1
                if pair_count >= max_pairs:
                    break
            if pair_count >= max_pairs:
                break
    return records
