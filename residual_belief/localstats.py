"""Attribution controls matched on local image statistics.

Under box replacement the edit that removes a surviving object j is the
rectangle ``bbox_mask(mask_j)`` of the reference renderer: the tight box of the
silhouette, padded by ``int(round(size * 0.05))`` per side and clipped at the
image border, filled with the per-channel median of the image it is applied to
(the target-removed image).  The reference geometric control translates j's
silhouette to a location whose padded rectangle overlaps no annotated object
(at most 256 seeded attempts).

The local-statistics control is chosen among *all* valid translations of the
same silhouette as the one whose rectangle is closest to j's rectangle in
eight statistics of the target-removed image:

  1-3  mean R, G, B
  4    log(1 + total colour variance)
  5    edge density: share of pixels whose Sobel gradient (unit-step
       normalised) is at least 20 grey levels
  6    texture energy: log(1 + mean squared Laplacian)
  7    local contrast: RMS contrast (standard deviation of luminance)
  8    edit magnitude: mean RGB distance between the pixels and the fill
       colour that box replacement writes over them

Distance: Euclidean after dividing each statistic by its standard deviation
over all source rectangles of the cohort (equal weights).  Ties are broken by
a SHA-256 of row, annotation and position.  Only numpy and scipy are needed,
so placements can be computed before any GPU work and frozen.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage

PADDING_FRACTION = 0.05
EDGE_THRESHOLD = 20.0
FEATURES = [
    "mean_r",
    "mean_g",
    "mean_b",
    "log_colour_variance",
    "edge_density",
    "log_texture_energy",
    "rms_contrast",
    "edit_magnitude",
]


def padded_rect(y1: int, y2: int, x1: int, x2: int, height: int, width: int) -> tuple[int, int, int, int]:
    """Same arithmetic as the reference ``bbox_mask`` (padding_fraction=0.05)."""
    pad_x = int(round((x2 - x1) * PADDING_FRACTION))
    pad_y = int(round((y2 - y1) * PADDING_FRACTION))
    return (max(0, y1 - pad_y), min(height, y2 + pad_y), max(0, x1 - pad_x), min(width, x2 + pad_x))


def tight_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def effective_rect(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    box = tight_box(mask)
    if box is None:
        return None
    return padded_rect(*box, mask.shape[0], mask.shape[1])


def rect_mask(shape: tuple[int, int], rect: tuple[int, int, int, int]) -> np.ndarray:
    out = np.zeros(shape, dtype=bool)
    y1, y2, x1, x2 = rect
    out[y1:y2, x1:x2] = True
    return out


def place_silhouette(mask: np.ndarray, top: int, left: int) -> np.ndarray:
    """The translated silhouette that the reference renderer would erase."""
    y1, y2, x1, x2 = tight_box(mask)
    crop = mask[y1:y2, x1:x2]
    out = np.zeros_like(mask, dtype=bool)
    out[top : top + crop.shape[0], left : left + crop.shape[1]] = crop
    return out


def median_fill(image: np.ndarray) -> np.ndarray:
    """Exactly the reference fill: per-channel median, cast to uint8."""
    return np.median(image.reshape(-1, 3), axis=0).astype(np.uint8)


def box_replace(image: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray:
    out = image.copy()
    y1, y2, x1, x2 = rect
    out[y1:y2, x1:x2] = median_fill(image)
    return out


def _sat(values: np.ndarray) -> np.ndarray:
    table = np.zeros((values.shape[0] + 1, values.shape[1] + 1), dtype=np.float64)
    table[1:, 1:] = values.astype(np.float64).cumsum(axis=0).cumsum(axis=1)
    return table


def _box_sum(table: np.ndarray, y1, y2, x1, x2) -> np.ndarray:
    return table[y2, x2] - table[y1, x2] - table[y2, x1] + table[y1, x1]


@dataclass
class FeatureMaps:
    tables: dict[str, np.ndarray]
    height: int
    width: int
    centres: dict[str, float]


def feature_maps(image: np.ndarray) -> FeatureMaps:
    """Summed-area tables of the per-pixel quantities behind the 8 statistics.

    ``image`` is the target-removed RGB image (uint8) on which the surviving
    object's edit and its control are applied.
    """
    rgb = image.astype(np.float64)
    luminance = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gradient = np.hypot(ndimage.sobel(luminance, axis=1), ndimage.sobel(luminance, axis=0)) / 4.0
    laplacian = ndimage.laplace(luminance)
    fill = median_fill(image).astype(np.float64)
    distance_to_fill = np.sqrt(((rgb - fill[None, None, :]) ** 2).sum(axis=2))
    # Values are centred on their image mean before summation, so that means and
    # variances of small rectangles do not lose precision to cancellation.
    centres = {"r": rgb[..., 0].mean(), "g": rgb[..., 1].mean(), "b": rgb[..., 2].mean(), "y": luminance.mean()}
    centred = {"r": rgb[..., 0] - centres["r"], "g": rgb[..., 1] - centres["g"],
               "b": rgb[..., 2] - centres["b"], "y": luminance - centres["y"]}
    maps = {
        **centred,
        **{f"{k}2": v**2 for k, v in centred.items()},
        "edge": (gradient >= EDGE_THRESHOLD).astype(np.float64),
        "lap2": laplacian**2,
        "dist": distance_to_fill,
    }
    return FeatureMaps({key: _sat(value) for key, value in maps.items()}, image.shape[0], image.shape[1], centres)


def rect_features(maps: FeatureMaps, y1, y2, x1, x2) -> dict[str, np.ndarray]:
    """Vectorised statistics for one rectangle or a grid of rectangles."""
    t = maps.tables
    area = (y2 - y1) * (x2 - x1)
    area = np.asarray(area, dtype=np.float64)

    def mean(key: str) -> np.ndarray:
        return _box_sum(t[key], y1, y2, x1, x2) / area

    c = maps.centres
    dr, dg, db, dy = mean("r"), mean("g"), mean("b"), mean("y")
    variance = (
        np.maximum(mean("r2") - dr**2, 0.0)
        + np.maximum(mean("g2") - dg**2, 0.0)
        + np.maximum(mean("b2") - db**2, 0.0)
    )
    return {
        "mean_r": dr + c["r"],
        "mean_g": dg + c["g"],
        "mean_b": db + c["b"],
        "log_colour_variance": np.log1p(variance),
        "edge_density": mean("edge"),
        "log_texture_energy": np.log1p(mean("lap2")),
        "rms_contrast": np.sqrt(np.maximum(mean("y2") - dy**2, 0.0)),
        "edit_magnitude": mean("dist"),
    }


def forbidden_mask_box(row: dict[str, Any], decode, effective_target_rect) -> np.ndarray:
    """Reference attribution-stage rule: target's effective box plus every residual's effective box."""
    height, width = int(row["height"]), int(row["width"])
    forbidden = rect_mask((height, width), effective_target_rect)
    for ann in row["residual_annotations"]:
        rect = effective_rect(decode(ann, height, width))
        if rect is not None:
            forbidden[rect[0] : rect[1], rect[2] : rect[3]] = True
    return forbidden


def _tie_key(row_id: str, annotation_id: int, top: int, left: int) -> str:
    return hashlib.sha256(f"{row_id}:{annotation_id}:localstat:{top}:{left}".encode()).hexdigest()


def choose_localstat_control(
    maps: FeatureMaps,
    forbidden: np.ndarray,
    source_mask: np.ndarray,
    scales: dict[str, float],
    row_id: str,
    annotation_id: int,
) -> dict[str, Any]:
    """Best-matching valid translation of ``source_mask`` (zero forbidden overlap)."""
    height, width = forbidden.shape
    box = tight_box(source_mask)
    if box is None:
        return {"valid": False, "reason": "empty_mask"}
    sy1, sy2, sx1, sx2 = box
    h, w = sy2 - sy1, sx2 - sx1
    source_rect = padded_rect(sy1, sy2, sx1, sx2, height, width)
    source = {k: float(v) for k, v in rect_features(maps, *source_rect).items()}
    if h > height or w > width:
        return {"valid": False, "reason": "no_translation", "source_rect": list(source_rect), "source_features": source}
    pad_x = int(round(w * PADDING_FRACTION))
    pad_y = int(round(h * PADDING_FRACTION))
    tops = np.arange(0, height - h + 1)
    lefts = np.arange(0, width - w + 1)
    y1 = np.maximum(0, tops - pad_y)[:, None]
    y2 = np.minimum(height, tops + h + pad_y)[:, None]
    x1 = np.maximum(0, lefts - pad_x)[None, :]
    x2 = np.minimum(width, lefts + w + pad_x)[None, :]
    overlap = _box_sum(_sat(forbidden), y1, y2, x1, x2)
    valid = overlap == 0
    n_valid = int(valid.sum())
    result: dict[str, Any] = {
        "source_rect": list(source_rect),
        "source_features": source,
        "n_candidates": int(valid.size),
        "n_valid": n_valid,
        "height": int(h),
        "width": int(w),
    }
    if n_valid == 0:
        result.update({"valid": False, "reason": "no_zero_overlap_location"})
        return result
    candidate = rect_features(maps, y1, y2, x1, x2)
    distance_sq = np.zeros(valid.shape, dtype=np.float64)
    for name in FEATURES:
        distance_sq += ((candidate[name] - source[name]) / scales[name]) ** 2
    distance_sq[~valid] = np.inf
    best = float(distance_sq.min())
    tied = np.argwhere(distance_sq <= best + 1e-12)
    if len(tied) > 1:
        keys = [_tie_key(row_id, annotation_id, int(tops[i]), int(lefts[j])) for i, j in tied]
        i, j = tied[int(np.argmin(keys))]
    else:
        i, j = tied[0]
    top, left = int(tops[i]), int(lefts[j])
    rect = (int(y1[i, 0]), int(y2[i, 0]), int(x1[0, j]), int(x2[0, j]))
    control = {k: float(v) for k, v in rect_features(maps, *rect).items()}
    result.update(
        {
            "valid": True,
            "top": top,
            "left": left,
            "control_rect": list(rect),
            "control_features": control,
            "standardized_distance": math.sqrt(best),
            "n_tied": int(len(tied)),
        }
    )
    return result


def standardized_distance(a: dict[str, float], b: dict[str, float], scales: dict[str, float]) -> float:
    return math.sqrt(sum(((a[k] - b[k]) / scales[k]) ** 2 for k in FEATURES))


# ---------------------------------------------------------------- adjacency-matched control

def tight_box_gap(mask: np.ndarray, target_mask: np.ndarray) -> float:
    """Pixel gap between the tight boxes of two masks; the reference ``relative_geometry`` arithmetic
    (inclusive maxima) before its division by the image diagonal."""
    ys, xs = np.where(mask)
    target_ys, target_xs = np.where(target_mask)
    if not len(xs) or not len(target_xs):
        return float("nan")
    x_gap = max(0, int(target_xs.min()) - int(xs.max()), int(xs.min()) - int(target_xs.max()))
    y_gap = max(0, int(target_ys.min()) - int(ys.max()), int(ys.min()) - int(target_ys.max()))
    return float(np.hypot(x_gap, y_gap))


def residual_forbidden_mask(row: dict[str, Any], decode) -> np.ndarray:
    """Effective rectangles of every surviving object; the target's own rectangle is left free."""
    height, width = int(row["height"]), int(row["width"])
    forbidden = np.zeros((height, width), dtype=bool)
    for ann in row["residual_annotations"]:
        rect = effective_rect(decode(ann, height, width))
        if rect is not None:
            forbidden[rect[0] : rect[1], rect[2] : rect[3]] = True
    return forbidden


def _rect_intersection(y1, y2, x1, x2, rect) -> np.ndarray:
    ty1, ty2, tx1, tx2 = rect
    return np.maximum(0, np.minimum(y2, ty2) - np.maximum(y1, ty1)) * np.maximum(0, np.minimum(x2, tx2) - np.maximum(x1, tx1))


def _adjacent_tie_key(row_id: str, annotation_id: int, top: int, left: int) -> str:
    return hashlib.sha256(f"{row_id}:{annotation_id}:adjacent:{top}:{left}".encode()).hexdigest()


def choose_adjacent_control(
    maps: FeatureMaps,
    residual_forbidden: np.ndarray,
    source_mask: np.ndarray,
    target_rect: tuple[int, int, int, int],
    scales: dict[str, float],
    row_id: str,
    annotation_id: int,
    tolerance: float = 0.05,
) -> dict[str, Any]:
    """Adjacency-matched control: the translation of ``source_mask`` whose padded rectangle overlaps no surviving
    object, meets the target's effective rectangle, overlaps it by the same area as the source
    rectangle does (within ``tolerance`` of the source area) and has the source's area (same
    tolerance); among these, the nearest to the source in the standardized local statistics."""
    height, width = residual_forbidden.shape
    box = tight_box(source_mask)
    if box is None:
        return {"valid": False, "reason": "empty_mask"}
    sy1, sy2, sx1, sx2 = box
    h, w = sy2 - sy1, sx2 - sx1
    source_rect = padded_rect(sy1, sy2, sx1, sx2, height, width)
    source_area = float((source_rect[1] - source_rect[0]) * (source_rect[3] - source_rect[2]))
    source_overlap = float(_rect_intersection(source_rect[0], source_rect[1], source_rect[2], source_rect[3], target_rect))
    source = {k: float(v) for k, v in rect_features(maps, *source_rect).items()}
    result: dict[str, Any] = {
        "source_rect": list(source_rect), "source_area": source_area, "source_target_overlap": source_overlap,
        "target_rect": list(target_rect), "source_features": source, "tolerance": tolerance,
        "height": int(h), "width": int(w),
    }
    pad_x = int(round(w * PADDING_FRACTION))
    pad_y = int(round(h * PADDING_FRACTION))
    tops = np.arange(0, height - h + 1)
    lefts = np.arange(0, width - w + 1)
    y1 = np.maximum(0, tops - pad_y)[:, None]
    y2 = np.minimum(height, tops + h + pad_y)[:, None]
    x1 = np.maximum(0, lefts - pad_x)[None, :]
    x2 = np.minimum(width, lefts + w + pad_x)[None, :]
    free = _box_sum(_sat(residual_forbidden), y1, y2, x1, x2) == 0
    ty1, ty2, tx1, tx2 = target_rect
    meets = (y1 <= ty2) & (y2 >= ty1) & (x1 <= tx2) & (x2 >= tx1)
    area = ((y2 - y1) * (x2 - x1)).astype(np.float64)
    overlap = _rect_intersection(y1, y2, x1, x2, target_rect).astype(np.float64)
    same_overlap = np.abs(overlap - source_overlap) <= tolerance * source_area
    same_area = np.abs(area - source_area) <= tolerance * source_area
    valid = free & meets & same_overlap & same_area
    result.update({
        "n_candidates": int(valid.size), "n_free": int(free.sum()), "n_free_meeting": int((free & meets).sum()),
        "n_valid": int(valid.sum()),
    })
    if not valid.any():
        reason = "no_free_location" if not free.any() else "no_free_location_meeting_target" if not (free & meets).any() else "no_location_with_equal_added_area"
        result.update({"valid": False, "reason": reason})
        return result
    candidate = rect_features(maps, y1, y2, x1, x2)
    distance_sq = np.zeros(valid.shape, dtype=np.float64)
    for name in FEATURES:
        distance_sq += ((candidate[name] - source[name]) / scales[name]) ** 2
    distance_sq[~valid] = np.inf
    best = float(distance_sq.min())
    tied = np.argwhere(distance_sq <= best + 1e-12)
    if len(tied) > 1:
        keys = [_adjacent_tie_key(row_id, annotation_id, int(tops[i]), int(lefts[j])) for i, j in tied]
        i, j = tied[int(np.argmin(keys))]
    else:
        i, j = tied[0]
    rect = (int(y1[i, 0]), int(y2[i, 0]), int(x1[0, j]), int(x2[0, j]))
    result.update({
        "valid": True, "top": int(tops[i]), "left": int(lefts[j]), "control_rect": list(rect),
        "control_area": float(area[i, j]), "control_target_overlap": float(overlap[i, j]),
        "control_features": {k: float(v) for k, v in rect_features(maps, *rect).items()},
        "standardized_distance": math.sqrt(best), "n_tied": int(len(tied)),
    })
    return result
