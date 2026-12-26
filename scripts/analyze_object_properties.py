#!/usr/bin/env python
"""Regression of matched specificity on properties of the surviving object.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation-pairs", required=True)
    parser.add_argument("--ann-file", required=True)
    parser.add_argument("--pair-interactions")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--permutations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260810)
    return parser.parse_args()


def row_mean_interval(
    values: pd.Series,
    row_ids: pd.Series,
    repeats: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    row_values = pd.DataFrame({"value": values, "row_id": row_ids}).groupby("row_id").value.mean()
    array = row_values.to_numpy(dtype=float)
    draws = np.empty(repeats, dtype=float)
    for index in range(repeats):
        draws[index] = rng.choice(array, size=len(array), replace=True).mean()
    return (
        float(array.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def row_sign_flip_p(
    values: pd.Series,
    row_ids: pd.Series,
    permutations: int,
    rng: np.random.Generator,
) -> float:
    array = (
        pd.DataFrame({"value": values, "row_id": row_ids})
        .groupby("row_id")
        .value.mean()
        .to_numpy(dtype=float)
    )
    observed = abs(array.mean())
    exceed = 0
    for start in range(0, permutations, 1000):
        count = min(1000, permutations - start)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(count, len(array)))
        exceed += int((np.abs((signs * array).mean(axis=1)) >= observed).sum())
    return float((exceed + 1) / (permutations + 1))


def category_statistics(coco: dict) -> dict[tuple[str, str], dict[str, float]]:
    names = {int(item["id"]): item["name"] for item in coco["categories"]}
    present_by_image: dict[int, set[int]] = defaultdict(set)
    for ann in coco["annotations"]:
        if not ann.get("iscrowd", 0):
            present_by_image[int(ann["image_id"])].add(int(ann["category_id"]))
    image_count = len(coco["images"])
    counts: dict[int, int] = defaultdict(int)
    cooccurrence: dict[tuple[int, int], int] = defaultdict(int)
    for present in present_by_image.values():
        for left in present:
            counts[left] += 1
            for right in present:
                cooccurrence[(left, right)] += 1
    result = {}
    for left_id, left_name in names.items():
        for right_id, right_name in names.items():
            joint = cooccurrence[(left_id, right_id)]
            pmi = math.log2(
                ((joint + 0.5) * image_count)
                / ((counts[left_id] + 0.5) * (counts[right_id] + 0.5))
            )
            conditional = (joint + 0.5) / (counts[left_id] + 1.0)
            result[(left_name, right_name)] = {
                "coco_val_pmi": pmi,
                "coco_val_p_residual_given_target": conditional,
                "coco_val_cooccurrence_images": joint,
            }
    return result


def main() -> int:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(args.ablation_pairs)
    pairs = pairs[pairs.primary_eligible.astype(str).str.lower().isin(["true", "1"])].copy()
    coco = json.loads(Path(args.ann_file).read_text(encoding="utf-8"))
    semantic = category_statistics(coco)
    semantic_frame = pd.DataFrame(
        [
            {
                "target_category": target,
                "residual_category": residual,
                **values,
            }
            for (target, residual), values in semantic.items()
        ]
    )
    pairs = pairs.merge(semantic_frame, on=["target_category", "residual_category"], how="left")
    pairs["log_residual_area_frac"] = np.log(pairs.mask_area_frac.clip(lower=1e-8))
    pairs["control_minus_residual_distance"] = (
        pairs.target_center_distance_norm_control - pairs.target_center_distance_norm
    )
    pairs["control_minus_residual_gap"] = (
        pairs.target_bbox_gap_norm_control - pairs.target_bbox_gap_norm
    )
    pairs["log_edit_area_ratio"] = np.log(
        (pairs.edited_pixels + 1) / (pairs.edited_pixels_control + 1)
    )
    continuous = [
        "coco_val_pmi",
        "coco_val_p_residual_given_target",
        "log_residual_area_frac",
        "target_center_distance_norm",
        "control_minus_residual_distance",
        "target_bbox_gap_norm",
        "control_minus_residual_gap",
        "log_edit_area_ratio",
        "object_count",
    ]
    for column in continuous:
        std = pairs[column].std()
        pairs[f"z_{column}"] = (pairs[column] - pairs[column].mean()) / std if std > 0 else 0.0
    pairs.to_csv(out_dir / "mechanism_features.csv", index=False)

    formula = (
        "specificity_log_odds ~ z_coco_val_pmi + z_log_residual_area_frac + "
        "z_target_center_distance_norm + z_control_minus_residual_distance + "
        "z_target_bbox_gap_norm + z_control_minus_residual_gap + "
        "z_log_edit_area_ratio + z_object_count + C(prompt_id)"
    )
    regression = smf.ols(formula, data=pairs).fit(
        cov_type="cluster", cov_kwds={"groups": pairs.row_id}
    )
    confidence = regression.conf_int()
    regression_rows = [
        {
            "term": term,
            "coefficient": float(regression.params[term]),
            "std_error_clustered": float(regression.bse[term]),
            "p_value": float(regression.pvalues[term]),
            "ci_low": float(confidence.loc[term, 0]),
            "ci_high": float(confidence.loc[term, 1]),
        }
        for term in regression.params.index
    ]
    pd.DataFrame(regression_rows).to_csv(out_dir / "mechanism_regression.csv", index=False)

    semantic_summary = (
        pairs.groupby(["target_category", "residual_category"])
        .agg(
            n=("specificity_log_odds", "size"),
            rows=("row_id", "nunique"),
            mean_specificity=("specificity_log_odds", "mean"),
            pmi=("coco_val_pmi", "first"),
            conditional_cooccurrence=("coco_val_p_residual_given_target", "first"),
            mean_distance=("target_center_distance_norm", "mean"),
        )
        .reset_index()
        .sort_values(["n", "mean_specificity"], ascending=[False, False])
    )
    semantic_summary.to_csv(out_dir / "semantic_spatial_pairs.csv", index=False)

    interaction_manifest = {"available": False}
    if args.pair_interactions and Path(args.pair_interactions).exists():
        interactions = pd.read_json(args.pair_interactions, lines=True)
        if len(interactions):
            interactions.to_csv(out_dir / "multiobject_interactions.csv", index=False)
            total_interaction_tests = len(interactions)
            total_interaction_rows = int(interactions.row_id.nunique())
            if "formal_pair_interaction_eligible" in interactions:
                interactions = interactions[
                    interactions.formal_pair_interaction_eligible.astype(bool)
                ].copy()
            construction = (
                interactions.pair_effective_mask_construction.fillna("unspecified")
                if "pair_effective_mask_construction" in interactions
                else pd.Series("unspecified", index=interactions.index)
            )
            construction_counts = {
                str(key): int(value) for key, value in construction.value_counts().items()
            }
            control_construction = (
                interactions.pair_control_effective_mask_construction.fillna(
                    "unspecified"
                )
                if "pair_control_effective_mask_construction" in interactions
                else pd.Series("unspecified", index=interactions.index)
            )
            control_construction_counts = {
                str(key): int(value)
                for key, value in control_construction.value_counts().items()
            }
            valid_union = bool(len(interactions)) and (
                construction.eq("union_of_individual_effective_masks").all()
                and control_construction.eq(
                    "rigid_translation_of_pair_effective_union"
                ).all()
                and "interaction_specificity_log_odds" in interactions
            )
            if valid_union:
                mean_interaction, interaction_lower, interaction_upper = row_mean_interval(
                    interactions.interaction_specificity_log_odds,
                    interactions.row_id,
                    args.bootstrap,
                    rng,
                )
                interaction_manifest = {
                    "available": True,
                    "all_audited_tests": total_interaction_tests,
                    "all_audited_rows": total_interaction_rows,
                    "tests": len(interactions),
                    "rows": int(interactions.row_id.nunique()),
                    "pair_mask_construction_counts": construction_counts,
                    "pair_control_mask_construction_counts": (
                        control_construction_counts
                    ),
                    "pair_area_is_exact_union_of_single_effective_masks": True,
                    "paired_union_random_region_control": True,
                    "pair_control_preserves_component_geometry_by_rigid_translation": True,
                    "formal_subset_requires_exact_pair_control_area_match": True,
                    "interaction_estimand": (
                        "pair_specificity - left_specificity - right_specificity"
                    ),
                    "test_weighted_mean_interaction_specificity_log_odds": float(
                        interactions.interaction_specificity_log_odds.mean()
                    ),
                    "row_weighted_mean_interaction_specificity_log_odds": (
                        mean_interaction
                    ),
                    "row_bootstrap_ci": [interaction_lower, interaction_upper],
                    "row_sign_flip_p": row_sign_flip_p(
                        interactions.interaction_specificity_log_odds,
                        interactions.row_id,
                        args.permutations,
                        rng,
                    ),
                    "positive_synergy_rate": float(
                        (interactions.interaction_specificity_log_odds > 0).mean()
                    ),
                    "strong_synergy_rate_gt_0_5": float(
                        (interactions.interaction_specificity_log_odds > 0.5).mean()
                    ),
                    "bootstrap_repeats": args.bootstrap,
                    "permutations": args.permutations,
                }
            else:
                interaction_manifest = {
                    "available": False,
                    "reason": (
                        "Pair edits are not certified as the exact union of the two "
                        "single-object effective masks; interaction inference suppressed."
                    ),
                    "tests_retained_as_edit_stress_check": total_interaction_tests,
                    "rows": total_interaction_rows,
                    "pair_mask_construction_counts": construction_counts,
                    "pair_control_mask_construction_counts": (
                        control_construction_counts
                    ),
                }
    manifest = {
        "primary_population_only": True,
        "matched_random_specificity_outcome": True,
        "cluster_robust_unit": "row_id",
        "regression_formula": formula,
        "standardized_continuous_predictors": True,
        "semantic_external_evidence": "COCO val image-level co-occurrence PMI",
        "multiobject_interactions": interaction_manifest,
        "rows": int(pairs.row_id.nunique()),
        "ablation_pairs": len(pairs),
    }
    (out_dir / "mechanism_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
