#!/usr/bin/env python
"""Matched specificity of surviving objects for one run of the attribution stage.

Image-weighted mean with image-bootstrap interval and sign-flip test, strata, and the rules by which an
object may be selected.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", action="append", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--permutations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--min-pair-n", type=int, default=8)
    return parser.parse_args()


def load_jsonl(path: Path) -> pd.DataFrame:
    return pd.DataFrame(
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def ci_rows(values: pd.Series, row_ids: pd.Series, n_boot: int, rng: np.random.Generator) -> list[float]:
    frame = pd.DataFrame({"value": values.astype(float), "row_id": row_ids}).dropna()
    grouped = frame.groupby("row_id")["value"].mean()
    array = grouped.to_numpy()
    if not len(array):
        return [float("nan"), float("nan")]
    boot = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        boot[index] = rng.choice(array, size=len(array), replace=True).mean()
    return [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def sign_flip_p(values: np.ndarray, n_perm: int, rng: np.random.Generator) -> float:
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan")
    observed = abs(values.mean())
    exceed = 0
    chunk = 1000
    for start in range(0, n_perm, chunk):
        current = min(chunk, n_perm - start)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(current, len(values)))
        exceed += int((np.abs((signs * values).mean(axis=1)) >= observed).sum())
    return float((exceed + 1) / (n_perm + 1))


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for score_path in args.scores:
        frame = load_jsonl(Path(score_path))
        frame["score_source"] = str(score_path)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    keys = ["score_source", "model_id", "erasure", "row_id", "prompt_id"]
    base = data[data.view_type == "target_erased"][keys + ["p_yes", "yes_no_log_odds"]].rename(
        columns={"p_yes": "base_p_yes", "yes_no_log_odds": "base_log_odds"}
    )
    observed = data[data.view_type == "observed"][keys + ["p_yes", "yes_no_log_odds"]].rename(
        columns={"p_yes": "observed_p_yes", "yes_no_log_odds": "observed_log_odds"}
    )
    merged_base = base.merge(observed, on=keys, how="left")
    merged_base["primary_eligible"] = (
        (merged_base.observed_p_yes >= 0.5) & (merged_base.base_p_yes >= 0.5)
    )
    summary_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(args.seed)
    for group_key, group in merged_base.groupby(["score_source", "model_id", "erasure", "prompt_id"]):
        grounded = group[group.observed_p_yes >= 0.5]
        persistent = grounded[grounded.base_p_yes >= 0.5]
        observed_correct = (group.observed_p_yes >= 0.5).astype(float)
        erased_false_yes = (group.base_p_yes >= 0.5).astype(float)
        grounded_false_yes = (grounded.base_p_yes >= 0.5).astype(float)
        summary_rows.append(
            {
                "score_source": group_key[0],
                "model_id": group_key[1],
                "erasure": group_key[2],
                "prompt_id": group_key[3],
                "rows": int(len(group)),
                "observed_accuracy": float((group.observed_p_yes >= 0.5).mean()),
                "observed_accuracy_ci": ci_rows(
                    observed_correct, group.row_id, args.bootstrap, rng
                ),
                "mean_target_erased_p_yes": float(group.base_p_yes.mean()),
                "target_erased_false_yes_rate": float((group.base_p_yes >= 0.5).mean()),
                "target_erased_false_yes_rate_ci": ci_rows(
                    erased_false_yes, group.row_id, args.bootstrap, rng
                ),
                "grounded_rows": int(len(grounded)),
                "grounded_false_yes_rate": float((grounded.base_p_yes >= 0.5).mean()) if len(grounded) else None,
                "grounded_false_yes_rate_ci": ci_rows(
                    grounded_false_yes, grounded.row_id, args.bootstrap, rng
                ) if len(grounded) else None,
                "persistent_grounded_unique_rows": int(len(persistent)),
                "mean_target_erased_p_yes_ci": ci_rows(
                    group.base_p_yes, group.row_id, args.bootstrap, rng
                ),
            }
        )
    pd.DataFrame(summary_rows).to_csv(out_dir / "persistence_summary.csv", index=False)

    wrong_erasure = data[data.view_type == "observed_residual_ablation"].copy()
    wrong_erasure = wrong_erasure.merge(observed, on=keys, suffixes=("", "_observed"))
    wrong_erasure["wrong_erasure_drop_log_odds"] = (
        wrong_erasure.observed_log_odds - wrong_erasure.yes_no_log_odds
    )
    wrong_erasure["wrong_erasure_false_no"] = (
        (wrong_erasure.observed_p_yes >= 0.5) & (wrong_erasure.p_yes < 0.5)
    )
    wrong_summary = []
    for group_key, group in wrong_erasure.groupby(
        ["score_source", "model_id", "erasure", "prompt_id"]
    ):
        grounded = group[group.observed_p_yes >= 0.5]
        row_target_present_p_yes = group.groupby("row_id").p_yes.mean()
        row_grounded_test_false_no = (
            grounded.groupby("row_id").wrong_erasure_false_no.mean()
        )
        row_false_no = grounded.groupby("row_id").wrong_erasure_false_no.max()
        row_wrong_erasure_drop = (
            group.groupby("row_id").wrong_erasure_drop_log_odds.mean()
        )
        wrong_summary.append(
            {
                "score_source": group_key[0],
                "model_id": group_key[1],
                "erasure": group_key[2],
                "prompt_id": group_key[3],
                "wrong_erasure_tests": int(len(group)),
                "unique_rows": int(group.row_id.nunique()),
                "grounded_wrong_erasure_tests": int(len(grounded)),
                "point_estimate_weighting": "equal weight per row",
                "mean_target_present_p_yes": float(row_target_present_p_yes.mean()),
                "mean_target_present_p_yes_ci": ci_rows(
                    group.p_yes, group.row_id, args.bootstrap, rng
                ),
                "grounded_test_false_no_rate": float(row_grounded_test_false_no.mean())
                if len(row_grounded_test_false_no)
                else None,
                "grounded_test_false_no_rate_ci": ci_rows(
                    grounded.wrong_erasure_false_no.astype(float),
                    grounded.row_id,
                    args.bootstrap,
                    rng,
                ) if len(grounded) else None,
                "grounded_rows_with_any_false_no_rate": float(row_false_no.mean())
                if len(row_false_no)
                else None,
                "grounded_rows_with_any_false_no_rate_ci": ci_rows(
                    pd.Series(row_false_no.to_numpy(dtype=float)),
                    pd.Series(row_false_no.index.to_numpy()),
                    args.bootstrap,
                    rng,
                ) if len(row_false_no) else None,
                "mean_wrong_erasure_drop_log_odds": float(row_wrong_erasure_drop.mean()),
                "mean_wrong_erasure_drop_log_odds_ci": ci_rows(
                    group.wrong_erasure_drop_log_odds,
                    group.row_id,
                    args.bootstrap,
                    rng,
                ),
            }
        )
    pd.DataFrame(wrong_summary).to_csv(out_dir / "wrong_erasure_summary.csv", index=False)

    ablations = data[data.view_type == "residual_ablation"].copy()
    ablations = ablations.merge(merged_base, on=keys, suffixes=("", "_base"))
    ablations["delta_log_odds"] = ablations.base_log_odds - ablations.yes_no_log_odds
    ablations["delta_p_yes"] = ablations.base_p_yes - ablations.p_yes
    ablations["binary_flip"] = (ablations.base_p_yes >= 0.5) & (ablations.p_yes < 0.5)

    controls = data[data.view_type == "matched_random_ablation"].copy()
    control_audit = (
        controls.groupby(["score_source", "model_id", "erasure", "prompt_id"])
        .agg(
            attempted_controls=("row_id", "size"),
            unique_rows=("row_id", "nunique"),
            valid_zero_overlap_controls=("matched_control_valid", "sum"),
            zero_overlap_control_rate=("matched_control_valid", "mean"),
            mean_forbidden_overlap_frac=("forbidden_overlap_frac", "mean"),
        )
        .reset_index()
    )
    control_audit.to_csv(out_dir / "matched_control_audit.csv", index=False)
    control_attempts = controls.copy()
    control_attempts["residual_annotation_id"] = control_attempts[
        "matched_residual_annotation_id"
    ]
    selection_keys = [
        "score_source", "model_id", "erasure", "row_id", "residual_annotation_id"
    ]
    control_attempts = control_attempts.drop_duplicates(selection_keys)
    residual_geometry = ablations.drop_duplicates(selection_keys)[
        selection_keys
        + [
            "prompt_id",
            "residual_category",
            "mask_area_frac",
            "target_center_distance_norm",
            "target_bbox_gap_norm",
            "target_area_frac",
            "object_count",
        ]
    ]
    control_selection = residual_geometry.merge(
        control_attempts[selection_keys + ["matched_control_valid", "forbidden_overlap_frac"]],
        on=selection_keys,
        how="inner",
    )
    control_selection.to_csv(out_dir / "matched_control_selection_rows.csv", index=False)
    selection_summary = []
    geometry_columns = [
        "mask_area_frac",
        "target_center_distance_norm",
        "target_bbox_gap_norm",
        "target_area_frac",
        "object_count",
    ]
    for group_key, group in control_selection.groupby(["score_source", "model_id", "erasure"]):
        valid = group[group.matched_control_valid.astype(bool)]
        invalid = group[~group.matched_control_valid.astype(bool)]
        for metric in geometry_columns:
            valid_values = pd.to_numeric(valid[metric], errors="coerce").dropna()
            invalid_values = pd.to_numeric(invalid[metric], errors="coerce").dropna()
            pooled_sd = np.sqrt((valid_values.var() + invalid_values.var()) / 2)
            selection_summary.append(
                {
                    "score_source": group_key[0],
                    "model_id": group_key[1],
                    "erasure": group_key[2],
                    "metric": metric,
                    "valid_controls": int(len(valid_values)),
                    "invalid_controls": int(len(invalid_values)),
                    "valid_mean": float(valid_values.mean()),
                    "invalid_mean": float(invalid_values.mean()),
                    "standardized_mean_difference_valid_minus_invalid": (
                        float((valid_values.mean() - invalid_values.mean()) / pooled_sd)
                        if np.isfinite(pooled_sd) and pooled_sd > 0
                        else None
                    ),
                }
            )
    pd.DataFrame(selection_summary).to_csv(
        out_dir / "matched_control_selection_balance.csv", index=False
    )
    (
        control_selection.groupby(
            ["score_source", "model_id", "erasure", "residual_category"]
        )
        .agg(
            attempted_controls=("row_id", "size"),
            valid_controls=("matched_control_valid", "sum"),
            valid_rate=("matched_control_valid", "mean"),
        )
        .reset_index()
        .to_csv(out_dir / "matched_control_validity_by_category.csv", index=False)
    )
    all_controls = controls.copy()
    all_controls["residual_annotation_id"] = all_controls[
        "matched_residual_annotation_id"
    ]
    all_controls = all_controls.merge(base, on=keys, suffixes=("", "_base"))
    all_controls["control_delta_log_odds"] = (
        all_controls.base_log_odds - all_controls.yes_no_log_odds
    )
    all_controls["control_delta_p_yes"] = all_controls.base_p_yes - all_controls.p_yes
    pair_keys = keys + ["residual_annotation_id"]
    all_paired = ablations.merge(
        all_controls[
            pair_keys
            + [
                "control_delta_log_odds",
                "control_delta_p_yes",
                "edited_pixels",
                "matched_control_valid",
                "forbidden_overlap_frac",
            ]
        ],
        on=pair_keys,
        suffixes=("", "_control"),
    )
    valid_column = (
        "matched_control_valid_control"
        if "matched_control_valid_control" in all_paired
        else "matched_control_valid"
    )
    overlap_column = (
        "forbidden_overlap_frac_control"
        if "forbidden_overlap_frac_control" in all_paired
        else "forbidden_overlap_frac"
    )
    all_paired["matched_control_valid"] = (
        all_paired[valid_column].fillna(False).astype(bool)
    )
    all_paired["forbidden_overlap_frac"] = pd.to_numeric(
        all_paired[overlap_column], errors="coerce"
    ).fillna(1.0)
    all_paired["specificity_log_odds"] = (
        all_paired.delta_log_odds - all_paired.control_delta_log_odds
    )
    all_paired["edit_area_ratio"] = (
        (all_paired.edited_pixels_control + 1) / (all_paired.edited_pixels + 1)
    )
    all_paired.to_csv(out_dir / "all_ablation_pairs_control_sensitivity.csv", index=False)
    sensitivity_rows = []
    control_regimes = {
        "strict_zero_overlap": all_paired.matched_control_valid.astype(bool),
        "overlap_at_most_25pct": all_paired.forbidden_overlap_frac <= 0.25,
        "all_equal_area_controls_conservative": np.ones(len(all_paired), dtype=bool),
    }
    for population_name, population_mask in {
        "all_outcome_blind_rows": np.ones(len(all_paired), dtype=bool),
        "primary_persistent_grounded": all_paired.primary_eligible.astype(bool),
    }.items():
        for regime_name, regime_mask in control_regimes.items():
            population = all_paired[population_mask & regime_mask]
            for group_key, group in population.groupby(
                ["score_source", "model_id", "erasure", "prompt_id"]
            ):
                row_specificity = group.groupby("row_id").specificity_log_odds.mean()
                sensitivity_rows.append(
                    {
                        "analysis_population": population_name,
                        "control_regime": regime_name,
                        "score_source": group_key[0],
                        "model_id": group_key[1],
                        "erasure": group_key[2],
                        "prompt_id": group_key[3],
                        "ablation_pairs": int(len(group)),
                        "unique_rows": int(group.row_id.nunique()),
                        "row_weighted_mean_specificity_log_odds": float(
                            row_specificity.mean()
                        ),
                        "row_bootstrap_ci": ci_rows(
                            group.specificity_log_odds,
                            group.row_id,
                            args.bootstrap,
                            rng,
                        ),
                        "row_sign_flip_p": sign_flip_p(
                            row_specificity.to_numpy(), args.permutations, rng
                        ),
                        "mean_forbidden_overlap_frac": float(
                            group.forbidden_overlap_frac.mean()
                        ),
                        "mean_edit_area_ratio": float(group.edit_area_ratio.mean()),
                    }
                )
    pd.DataFrame(sensitivity_rows).to_csv(
        out_dir / "matched_control_sensitivity_summary.csv", index=False
    )
    controls = controls[controls.matched_control_valid.astype(bool)].copy()
    controls["residual_annotation_id"] = controls["matched_residual_annotation_id"]
    controls = controls.merge(base, on=keys, suffixes=("", "_base"))
    controls["control_delta_log_odds"] = controls.base_log_odds - controls.yes_no_log_odds
    controls["control_delta_p_yes"] = controls.base_p_yes - controls.p_yes
    paired = ablations.merge(
        controls[
            pair_keys
            + [
                "control_delta_log_odds",
                "control_delta_p_yes",
                "edited_pixels",
                "mask_area_frac",
                "target_center_distance_norm",
                "target_bbox_gap_norm",
            ]
        ],
        on=pair_keys,
        suffixes=("", "_control"),
    )
    paired["specificity_log_odds"] = paired.delta_log_odds - paired.control_delta_log_odds
    paired["specificity_p_yes"] = paired.delta_p_yes - paired.control_delta_p_yes
    paired.to_csv(out_dir / "all_ablation_pairs.csv", index=False)

    ablation_summaries: list[dict[str, Any]] = []
    populations = {
        "all_outcome_blind_rows": paired,
        "primary_persistent_grounded": paired[paired.primary_eligible],
    }
    for population_name, population in populations.items():
        for group_key, group in population.groupby(
            ["score_source", "model_id", "erasure", "prompt_id"]
        ):
            row_level_flips = group.groupby("row_id").binary_flip.max()
            row_specificity = group.groupby("row_id").specificity_log_odds.mean()
            ablation_summaries.append(
                {
                    "analysis_population": population_name,
                    "score_source": group_key[0],
                    "model_id": group_key[1],
                    "erasure": group_key[2],
                    "prompt_id": group_key[3],
                    "ablation_tests": int(len(group)),
                    "unique_rows_tested": int(group.row_id.nunique()),
                    "positive_binary_flip_tests": int(group.binary_flip.sum()),
                    "unique_rows_with_any_flip": int(row_level_flips.sum()),
                    "max_selected_any_flip_rate_not_specificity": float(row_level_flips.mean()),
                    "mean_residual_delta_log_odds": float(group.delta_log_odds.mean()),
                    "mean_matched_random_delta_log_odds": float(group.control_delta_log_odds.mean()),
                    "test_weighted_mean_paired_specificity_log_odds": float(
                        group.specificity_log_odds.mean()
                    ),
                    "row_weighted_mean_specificity_log_odds": float(
                        row_specificity.mean()
                    ),
                    "specificity_cluster_bootstrap_ci": ci_rows(
                        group.specificity_log_odds, group.row_id, args.bootstrap, rng
                    ),
                    "specificity_row_sign_flip_p": sign_flip_p(
                        row_specificity.to_numpy(), args.permutations, rng
                    ),
                }
            )
    pd.DataFrame(ablation_summaries).to_csv(out_dir / "ablation_summary.csv", index=False)

    primary = paired[paired.primary_eligible].copy()
    category_keys = [
        "score_source",
        "model_id",
        "erasure",
        "prompt_id",
        "target_category",
        "residual_category",
    ]
    # Multiple instances of the same residual category can occur in one image.
    # Aggregate those tests inside row_id before category-level estimation so
    # neither the point estimate nor the minimum-n rule treats them as
    # independent evidence.
    category_row_values = (
        primary.groupby(category_keys + ["row_id"], dropna=False)
        .agg(
            ablation_tests=("specificity_log_odds", "size"),
            delta_log_odds=("delta_log_odds", "mean"),
            control_delta_log_odds=("control_delta_log_odds", "mean"),
            specificity_log_odds=("specificity_log_odds", "mean"),
            any_binary_flip=("binary_flip", "max"),
        )
        .reset_index()
    )
    category_pairs = (
        category_row_values.groupby(category_keys, dropna=False)
        .agg(
            n=("ablation_tests", "sum"),
            unique_rows=("row_id", "nunique"),
            mean_delta_log_odds=("delta_log_odds", "mean"),
            mean_control_delta_log_odds=("control_delta_log_odds", "mean"),
            mean_specificity_log_odds=("specificity_log_odds", "mean"),
            flip_rate=("any_binary_flip", "mean"),
        )
        .reset_index()
    )
    category_pairs = category_pairs[
        category_pairs.unique_rows >= args.min_pair_n
    ].copy()
    p_values = []
    for _, row in category_pairs.iterrows():
        subset = category_row_values[
            (category_row_values.score_source == row.score_source)
            & (category_row_values.model_id == row.model_id)
            & (category_row_values.erasure == row.erasure)
            & (category_row_values.prompt_id == row.prompt_id)
            & (category_row_values.target_category == row.target_category)
            & (category_row_values.residual_category == row.residual_category)
        ]
        row_values = subset.specificity_log_odds.to_numpy()
        p_values.append(sign_flip_p(row_values, args.permutations, rng))
    category_pairs["permutation_p"] = p_values
    category_pairs["fdr_q"] = np.nan
    for _, indices in category_pairs.groupby(
        ["score_source", "model_id", "erasure", "prompt_id"]
    ).groups.items():
        idx = list(indices)
        category_pairs.loc[idx, "fdr_q"] = multipletests(
            category_pairs.loc[idx, "permutation_p"].to_numpy(), method="fdr_bh"
        )[1]
    category_pairs.sort_values(
        ["fdr_q", "mean_specificity_log_odds"], ascending=[True, False]
    ).to_csv(out_dir / "category_pair_specificity.csv", index=False)

    stability_rows = []
    stability_key = [
        "score_source",
        "model_id",
        "erasure",
        "row_id",
        "residual_annotation_id",
    ]
    wide = primary.pivot_table(
        index=stability_key, columns="prompt_id", values="specificity_log_odds"
    ).reset_index()
    prompt_ids = sorted(set(primary.prompt_id))
    for left_index, left in enumerate(prompt_ids):
        for right in prompt_ids[left_index + 1 :]:
            valid = wide[[left, right]].dropna()
            correlation = spearmanr(valid[left], valid[right]).statistic if len(valid) > 2 else np.nan
            stability_rows.append(
                {
                    "prompt_left": left,
                    "prompt_right": right,
                    "ablation_pairs": int(len(valid)),
                    "spearman_specificity": float(correlation),
                    "same_effect_direction": float(
                        (np.sign(valid[left]) == np.sign(valid[right])).mean()
                    ) if len(valid) else np.nan,
                }
            )
    pd.DataFrame(stability_rows).to_csv(out_dir / "prompt_stability.csv", index=False)

    pairs = data[data.view_type == "pair_ablation"].copy()
    interaction_rows = []
    if len(pairs):
        primary_singles = paired[paired.primary_eligible].copy()
        singles = primary_singles.set_index(keys + ["residual_annotation_id"])[
            ["delta_log_odds", "specificity_log_odds"]
        ]
        pairs["pair_key"] = pairs.residual_annotation_ids.map(
            lambda values: tuple(sorted(int(value) for value in values))
        )
        pair_controls = data[
            data.view_type == "pair_matched_random_ablation"
        ].copy()
        if len(pair_controls):
            pair_controls = pair_controls[
                pair_controls.matched_control_valid.astype(bool)
            ].copy()
            pair_controls["pair_key"] = pair_controls.matched_residual_annotation_ids.map(
                lambda values: tuple(sorted(int(value) for value in values))
            )
            pair_controls = pair_controls[
                keys
                + [
                    "pair_key",
                    "p_yes",
                    "yes_no_log_odds",
                    "edited_pixels",
                    "pair_effective_mask_construction",
                    "pair_effective_overlap_pixels",
                ]
            ].rename(
                columns={
                    "p_yes": "pair_control_p_yes",
                    "yes_no_log_odds": "pair_control_log_odds",
                    "edited_pixels": "pair_control_edited_pixels",
                    "pair_effective_mask_construction": (
                        "pair_control_effective_mask_construction"
                    ),
                    "pair_effective_overlap_pixels": (
                        "pair_control_effective_overlap_pixels"
                    ),
                }
            )
        pairs = pairs.merge(merged_base, on=keys, suffixes=("", "_base"))
        pairs = pairs[pairs.primary_eligible]
        if len(pair_controls):
            pairs = pairs.merge(
                pair_controls, on=keys + ["pair_key"], validate="one_to_one"
            )
        else:
            # Legacy runs are retained as edit stress checks, but without a
            # paired two-region control they cannot support interaction inference.
            pairs = pairs.iloc[0:0]
            for column in [
                "pair_control_p_yes",
                "pair_control_log_odds",
                "pair_control_edited_pixels",
                "pair_control_effective_mask_construction",
                "pair_control_effective_overlap_pixels",
            ]:
                pairs[column] = pd.Series(index=pairs.index, dtype="object")
        pairs["pair_drop_log_odds"] = pairs.base_log_odds - pairs.yes_no_log_odds
        pairs["pair_control_drop_log_odds"] = (
            pairs.base_log_odds - pairs.pair_control_log_odds
        )
        pairs["pair_specificity_log_odds"] = (
            pairs.pair_drop_log_odds - pairs.pair_control_drop_log_odds
        )
        for _, record in pairs.iterrows():
            left_id, right_id = record.residual_annotation_ids
            prefix = tuple(record[key] for key in keys)
            try:
                left = singles.loc[prefix + (left_id,)]
                right = singles.loc[prefix + (right_id,)]
                left_drop = float(left.delta_log_odds)
                right_drop = float(right.delta_log_odds)
                left_specificity = float(left.specificity_log_odds)
                right_specificity = float(right.specificity_log_odds)
            except KeyError:
                continue
            interaction_rows.append(
                {
                    **{key: record[key] for key in keys},
                    "target_category": record.target_category,
                    "residual_annotation_ids": record.residual_annotation_ids,
                    "residual_categories": record.residual_categories,
                    "left_drop_log_odds": left_drop,
                    "right_drop_log_odds": right_drop,
                    "left_specificity_log_odds": left_specificity,
                    "right_specificity_log_odds": right_specificity,
                    "pair_drop_log_odds": float(record.pair_drop_log_odds),
                    "pair_control_drop_log_odds": float(
                        record.pair_control_drop_log_odds
                    ),
                    "pair_specificity_log_odds": float(
                        record.pair_specificity_log_odds
                    ),
                    "pair_edited_pixels": int(record.edited_pixels),
                    "left_effective_pixels": int(
                        getattr(record, "left_effective_pixels", 0)
                    ),
                    "right_effective_pixels": int(
                        getattr(record, "right_effective_pixels", 0)
                    ),
                    "pair_effective_overlap_pixels": int(
                        getattr(record, "pair_effective_overlap_pixels", 0)
                    ),
                    "pair_effective_mask_construction": getattr(
                        record, "pair_effective_mask_construction", "unspecified"
                    ),
                    "pair_control_edited_pixels": int(
                        record.pair_control_edited_pixels
                    ),
                    "pair_control_effective_overlap_pixels": int(
                        record.pair_control_effective_overlap_pixels
                    ),
                    "pair_control_effective_mask_construction": (
                        record.pair_control_effective_mask_construction
                    ),
                    "pair_components_nonoverlapping": bool(
                        int(getattr(record, "pair_effective_overlap_pixels", 0)) == 0
                    ),
                    "pair_control_components_nonoverlapping": bool(
                        int(record.pair_control_effective_overlap_pixels) == 0
                    ),
                    "pair_control_exact_area_match": bool(
                        int(record.edited_pixels)
                        == int(record.pair_control_edited_pixels)
                    ),
                    "formal_pair_interaction_eligible": bool(
                        int(record.edited_pixels)
                        == int(record.pair_control_edited_pixels)
                    ),
                    "raw_drop_interaction_log_odds": float(
                        record.pair_drop_log_odds - left_drop - right_drop
                    ),
                    "interaction_specificity_log_odds": float(
                        record.pair_specificity_log_odds
                        - left_specificity
                        - right_specificity
                    ),
                }
            )
    pd.DataFrame(interaction_rows).to_json(
        out_dir / "pair_interactions.jsonl", orient="records", lines=True
    )

    audit = {
        "scores": args.scores,
        "rows": int(data.row_id.nunique()),
        "score_records": int(len(data)),
        "separates_ablation_tests_from_unique_rows": True,
        "uses_max_selected_rate_as_specificity": False,
        "primary_attribution_population": "observed-positive and target-erased-positive rows",
        "matched_random_region_control": True,
        "pair_interactions_require_paired_union_random_region_control": True,
        "matched_controls_require_zero_annotated_object_overlap": True,
        "matched_control_selection_balance_audited": True,
        "matched_control_overlap_sensitivity_analysis": [
            "strict_zero_overlap",
            "overlap_at_most_25pct",
            "all_equal_area_controls_conservative",
        ],
        "wrong_erasure_target_present_control": True,
        "continuous_yes_no_log_odds": True,
        "cluster_bootstrap_unit": "row",
        "permutation_test_unit": "row",
        "multiple_testing": "Benjamini-Hochberg within model/edit/prompt",
    }
    (out_dir / "analysis_manifest.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
