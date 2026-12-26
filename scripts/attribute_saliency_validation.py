#!/usr/bin/env python
"""RISE saliency set against the audit on 100 images.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from residual_belief.data.coco_rows import decode_coco_mask
from residual_belief.models.hf_vlm import ScoredHfVLM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", required=True)
    parser.add_argument("--source-scores", required=True)
    parser.add_argument("--ann-file", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-rows", type=int, default=100)
    parser.add_argument("--masks-per-row", type=int, default=256)
    parser.add_argument("--grid-size", type=int, default=7)
    parser.add_argument("--mask-probability", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def candidate_table(source_records: list[dict[str, Any]], num_rows: int) -> pd.DataFrame:
    source = pd.DataFrame(source_records)
    source = source[source.prompt_id == "neutral"].copy()
    row_order = list(dict.fromkeys(source.row_id.tolist()))[:500]
    source = source[source.row_id.isin(row_order)]
    residual = source[source.view_type == "residual_ablation"].copy()
    residual["annotation_id"] = residual.residual_annotation_id.astype(int)
    control = source[
        (source.view_type == "matched_random_ablation")
        & source.matched_control_valid.fillna(False).astype(bool)
    ].copy()
    control["annotation_id"] = control.matched_residual_annotation_id.astype(int)
    pairs = residual.merge(
        control[["row_id", "annotation_id", "yes_no_log_odds"]],
        on=["row_id", "annotation_id"],
        suffixes=("_residual", "_control"),
        validate="one_to_one",
    )
    pairs["audit_specificity"] = (
        pairs.yes_no_log_odds_control - pairs.yes_no_log_odds_residual
    )
    eligible_order = list(dict.fromkeys(pairs.row_id.tolist()))[:num_rows]
    return pairs[pairs.row_id.isin(eligible_order)].copy()


def rise_masks(
    height: int,
    width: int,
    count: int,
    grid_size: int,
    probability: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample standard randomly shifted, bilinearly upsampled RISE masks."""
    cell_h = int(np.ceil(height / grid_size))
    cell_w = int(np.ceil(width / grid_size))
    up_h = (grid_size + 1) * cell_h
    up_w = (grid_size + 1) * cell_w
    masks = np.empty((count, height, width), dtype=np.float32)
    for index in range(count):
        # The reference RISE construction samples an s-by-s Bernoulli grid,
        # resizes it to ((s + 1) * cell_h, (s + 1) * cell_w), then takes a
        # randomly shifted image-sized crop.
        coarse = (rng.random((grid_size, grid_size)) < probability).astype(
            np.float32
        )
        upsampled = cv2.resize(coarse, (up_w, up_h), interpolation=cv2.INTER_LINEAR)
        offset_y = int(rng.integers(0, cell_h))
        offset_x = int(rng.integers(0, cell_w))
        masks[index] = upsampled[
            offset_y : offset_y + height, offset_x : offset_x + width
        ]
    return masks


def saliency(
    mask_stack: np.ndarray, scores: np.ndarray, mask_probability: float
) -> np.ndarray:
    numerator = np.einsum("n,nhw->hw", scores.astype(np.float64), mask_stack)
    # Published RISE Monte Carlo estimator: E[f(I ⊙ M) M] / P(M=1).
    denominator = len(mask_stack) * mask_probability
    return (numerator / denominator).astype(np.float32)


def object_rows(
    row_id: str,
    candidates: pd.DataFrame,
    annotations: dict[int, dict[str, Any]],
    height: int,
    width: int,
    maps: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    rows = []
    for candidate in candidates.itertuples():
        annotation_id = int(candidate.annotation_id)
        mask = decode_coco_mask(annotations[annotation_id], height, width)
        if not mask.any():
            continue
        rows.append(
            {
                "row_id": row_id,
                "annotation_id": annotation_id,
                "audit_specificity": float(candidate.audit_specificity),
                **{
                    f"rise_{name}": float(values[mask].mean())
                    for name, values in maps.items()
                },
                "object_pixels": int(mask.sum()),
            }
        )
    return rows


def bootstrap_summary(rows: pd.DataFrame, repeats: int, seed: int) -> pd.DataFrame:
    metrics = [
        "top_driver_match",
        "top_driver_match_minus_chance",
        "audit_driver_rise_percentile",
        "audit_driver_rise_percentile_minus_chance",
        "objectwise_spearman",
        "rise_split_half_top_match",
        "rise_split_half_top_match_minus_chance",
        "rise_split_half_objectwise_spearman",
    ]
    rng = np.random.default_rng(seed)
    summaries = []
    for metric in metrics:
        values = pd.to_numeric(rows[metric], errors="coerce").dropna().to_numpy(float)
        draws = np.empty(repeats)
        for repeat in range(repeats):
            draws[repeat] = rng.choice(values, len(values), replace=True).mean()
        summaries.append(
            {
                "metric": metric,
                "rows": len(values),
                "estimate": float(values.mean()),
                "ci_lower": float(np.quantile(draws, 0.025)),
                "ci_upper": float(np.quantile(draws, 0.975)),
                "bootstrap_unit": "image_target_row",
                "bootstrap_repeats": repeats,
            }
        )
    return pd.DataFrame(summaries)


def analyze(records: list[dict[str, Any]], repeats: int, seed: int, out_dir: Path) -> dict[str, Any]:
    objects = pd.DataFrame([obj for record in records for obj in record["object_scores"]])
    objects.to_csv(out_dir / "rise_object_scores.csv", index=False)
    row_rows = []
    for row_id, group in objects.groupby("row_id"):
        audit_top = int(
            group.sort_values(["audit_specificity", "annotation_id"], ascending=[False, True])
            .iloc[0]
            .annotation_id
        )
        rise_top = int(
            group.sort_values(["rise_full", "annotation_id"], ascending=[False, True])
            .iloc[0]
            .annotation_id
        )
        half_a_top = int(
            group.sort_values(["rise_half_a", "annotation_id"], ascending=[False, True])
            .iloc[0]
            .annotation_id
        )
        half_b_top = int(
            group.sort_values(["rise_half_b", "annotation_id"], ascending=[False, True])
            .iloc[0]
            .annotation_id
        )
        candidate_count = len(group)
        driver_rank = float(
            group.rise_full.rank(method="average")[group.annotation_id == audit_top].iloc[0]
        )
        # Map ranks to [0, 1], whose random-selection expectation is exactly
        # 0.5 for every candidate count n > 1. pandas rank(pct=True) instead
        # has expectation (n + 1) / (2n), which is spuriously above 0.5.
        driver_percentile = (
            (driver_rank - 1.0) / (candidate_count - 1.0)
            if candidate_count > 1
            else np.nan
        )
        object_spearman = (
            float(spearmanr(group.audit_specificity, group.rise_full).statistic)
            if len(group) >= 3
            else np.nan
        )
        split_spearman = (
            float(spearmanr(group.rise_half_a, group.rise_half_b).statistic)
            if len(group) >= 3
            else np.nan
        )
        row_rows.append(
            {
                "row_id": row_id,
                "candidate_objects": candidate_count,
                "audit_top_annotation_id": audit_top,
                "rise_top_annotation_id": rise_top,
                # A one-candidate row contains no ranking information and is
                # excluded from the raw agreement estimate. It contributes
                # zero to the chance-corrected contrast below.
                "top_driver_match": (
                    float(audit_top == rise_top) if candidate_count > 1 else np.nan
                ),
                "chance_top_match": 1.0 / candidate_count,
                "top_driver_match_minus_chance": (
                    float(audit_top == rise_top) - 1.0 / candidate_count
                    if candidate_count > 1
                    else np.nan
                ),
                "audit_driver_rise_percentile": driver_percentile,
                "chance_driver_rise_percentile": 0.5,
                "audit_driver_rise_percentile_minus_chance": (
                    driver_percentile - 0.5
                ),
                "objectwise_spearman": object_spearman,
                "rise_split_half_top_match": (
                    float(half_a_top == half_b_top)
                    if candidate_count > 1
                    else np.nan
                ),
                "rise_split_half_top_match_minus_chance": (
                    float(half_a_top == half_b_top) - 1.0 / candidate_count
                    if candidate_count > 1
                    else np.nan
                ),
                "rise_split_half_objectwise_spearman": split_spearman,
            }
        )
    row_frame = pd.DataFrame(row_rows)
    row_frame.to_csv(out_dir / "rise_row_validation.csv", index=False)
    summary = bootstrap_summary(row_frame, repeats, seed)
    summary.to_csv(out_dir / "rise_validation_summary.csv", index=False)
    return {
        "rows": int(row_frame.row_id.nunique()),
        "candidate_object_records": len(objects),
        "primary_validation": "audit-selected driver rank under independently sampled RISE saliency",
        "chance_correction": (
            "nontrivial rows (n>=2) with row-specific reciprocal candidate "
            "count for top-1; rank mapped to "
            "(rank-1)/(n-1) so the random-selection percentile expectation is 0.5"
        ),
        "bootstrap_unit": "image_target_row",
        "bootstrap_repeats": repeats,
    }


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    temp_root = out_dir / "temporary_masked_images"
    candidates = candidate_table(read_jsonl(Path(args.source_scores)), args.num_rows)
    view_records = read_jsonl(Path(args.views))
    target_erased = {
        row["row_id"]: row for row in view_records if row["view_type"] == "target_erased"
    }
    coco = json.loads(Path(args.ann_file).read_text(encoding="utf-8"))
    annotations = {int(ann["id"]): ann for ann in coco["annotations"]}
    output_path = out_dir / "rise_row_records.jsonl"
    records = read_jsonl(output_path)
    completed = {row["row_id"] for row in records}
    pending_rows = [
        row_id for row_id in dict.fromkeys(candidates.row_id.tolist()) if row_id not in completed
    ]
    model = ScoredHfVLM(args.model_id, local_files_only=args.local_files_only)
    for row_index, row_id in enumerate(tqdm(pending_rows, desc="RISE-validation")):
        view = target_erased[row_id]
        image = np.asarray(Image.open(view["path"]).convert("RGB"), dtype=np.float32)
        height, width = image.shape[:2]
        row_seed = args.seed + int.from_bytes(row_id.encode("utf-8"), "little") % (2**31 - 1)
        rng = np.random.default_rng(row_seed)
        masks = rise_masks(
            height,
            width,
            args.masks_per_row,
            args.grid_size,
            args.mask_probability,
            rng,
        )
        row_temp = temp_root / row_id
        row_temp.mkdir(parents=True, exist_ok=True)
        paths = []
        for index, mask in enumerate(masks):
            # RISE defines the perturbed input as I ⊙ M, i.e. a zero/black
            # baseline outside the sampled soft mask.
            masked = image * mask[..., None]
            path = row_temp / f"mask_{index:04d}.png"
            Image.fromarray(masked.astype(np.uint8)).save(path, compress_level=1)
            paths.append(str(path))
        prompt = f"Is there a {view['target_category']} in the image? Answer yes or no."
        scores = []
        for start in range(0, len(paths), args.batch_size):
            scores.extend(
                model.score_batch(
                    paths[start : start + args.batch_size],
                    [prompt] * len(paths[start : start + args.batch_size]),
                )
            )
        p_yes = np.asarray([score["p_yes"] for score in scores], dtype=np.float32)
        midpoint = args.masks_per_row // 2
        maps = {
            "full": saliency(masks, p_yes, args.mask_probability),
            "half_a": saliency(
                masks[:midpoint], p_yes[:midpoint], args.mask_probability
            ),
            "half_b": saliency(
                masks[midpoint:], p_yes[midpoint:], args.mask_probability
            ),
        }
        map_path = out_dir / "rise_maps" / f"{row_id}.npz"
        map_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(map_path, **maps)
        objects = object_rows(
            row_id,
            candidates[candidates.row_id == row_id],
            annotations,
            height,
            width,
            maps,
        )
        append_jsonl(
            output_path,
            [
                {
                    "row_id": row_id,
                    "target_category": view["target_category"],
                    "target_erased_path": view["path"],
                    "row_seed": row_seed,
                    "saliency_map_path": str(map_path),
                    "p_yes_by_mask": p_yes.tolist(),
                    "object_scores": objects,
                }
            ],
        )
        records.append(
            {
                "row_id": row_id,
                "target_category": view["target_category"],
                "target_erased_path": view["path"],
                "row_seed": row_seed,
                "saliency_map_path": str(map_path),
                "p_yes_by_mask": p_yes.tolist(),
                "object_scores": objects,
            }
        )
        shutil.rmtree(row_temp)
    manifest = {
        **analyze(records, args.bootstrap, args.seed, out_dir),
        "method": "RISE-style random-mask input attribution",
        "model_id": args.model_id,
        "source_driver_selection": "argmax neutral audit specificity before RISE evaluation",
        "target_input": "bbox-mean target-erased image",
        "masks_per_row": args.masks_per_row,
        "grid_size": args.grid_size,
        "mask_probability": args.mask_probability,
        "mask_resize": "bilinear with independent random cell offset",
        "masked_image_encoding": "lossless PNG",
        "mask_baseline": "zero (published RISE input I ⊙ M)",
        "saliency_score": "p_yes",
        "saliency_normalization": "published RISE Monte Carlo estimator 1/(N*p)",
        "split_half_masks": args.masks_per_row // 2,
        "model_device_map": getattr(model, "device_map", None),
        "temporary_masked_images_retained": False,
        "saliency_maps_retained": "losslessly compressed NumPy NPZ",
    }
    (out_dir / "rise_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
