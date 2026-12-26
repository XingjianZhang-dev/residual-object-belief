#!/usr/bin/env python
"""Analysis of one run of the measurement stage.

Recognition gate, persistence, artefact-adjusted deletion effect and the control contrasts, with bootstrap
intervals over images and sign-flip tests.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from statsmodels.stats.multitest import multipletests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", action="append", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--permutations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--min-pair-n", type=int, default=8)
    parser.add_argument(
        "--rows-file",
        default=None,
        help="Optional outcome-blind cohort JSONL; restrict analysis to its row_id values.",
    )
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


def category_macro_ci(
    values: pd.Series,
    categories: pd.Series,
    row_ids: pd.Series,
    n_boot: int,
    rng: np.random.Generator,
) -> list[float]:
    frame = pd.DataFrame(
        {"value": values.astype(float), "category": categories, "row_id": row_ids}
    ).dropna()
    frame = frame.groupby("row_id", as_index=False).agg(
        value=("value", "mean"), category=("category", "first")
    )
    if frame.empty:
        return [float("nan"), float("nan")]
    boot = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample = frame.iloc[rng.integers(0, len(frame), size=len(frame))]
        boot[index] = sample.groupby("category").value.mean().mean()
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


def paired_binary_summary(
    target: pd.Series,
    comparator: pd.Series,
    row_ids: pd.Series,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Exact McNemar test and row-bootstrap paired risk difference."""
    frame = pd.DataFrame(
        {"target": target, "comparator": comparator, "row_id": row_ids}
    ).dropna()
    if not len(frame):
        return {
            "paired_rows": 0,
            "target_positive_comparator_negative": 0,
            "target_negative_comparator_positive": 0,
            "paired_risk_difference": np.nan,
            "paired_risk_difference_ci": [np.nan, np.nan],
            "mcnemar_exact_p": np.nan,
        }
    grouped = frame.assign(
        target=frame.target.astype(bool), comparator=frame.comparator.astype(bool)
    ).groupby("row_id")[["target", "comparator"]].max()
    b = int((grouped.target & ~grouped.comparator).sum())
    c = int((~grouped.target & grouped.comparator).sum())
    differences = (
        grouped.target.astype(float).to_numpy()
        - grouped.comparator.astype(float).to_numpy()
    )
    p_value = (
        float(binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue)
        if b + c
        else 1.0
    )
    boot = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        boot[index] = rng.choice(
            differences, size=len(differences), replace=True
        ).mean()
    return {
        "paired_rows": int(len(grouped)),
        "target_positive_comparator_negative": b,
        "target_negative_comparator_positive": c,
        "paired_risk_difference": float(differences.mean()),
        "paired_risk_difference_ci": [
            float(np.quantile(boot, 0.025)),
            float(np.quantile(boot, 0.975)),
        ],
        "mcnemar_exact_p": p_value,
    }


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for score_path in args.scores:
        frame = load_jsonl(Path(score_path))
        frame["score_source"] = str(score_path)
        frames.append(frame)
    all_data = pd.concat(frames, ignore_index=True)
    if args.rows_file:
        cohort = load_jsonl(Path(args.rows_file))
        if "row_id" not in cohort:
            raise ValueError("--rows-file must contain row_id")
        allowed_row_ids = set(cohort.row_id.astype(str))
        all_data = all_data[all_data.row_id.astype(str).isin(allowed_row_ids)].copy()
        if all_data.empty:
            raise ValueError("No score rows matched --rows-file")
    if "query_type" not in all_data:
        all_data["query_type"] = "target"
    all_data["query_type"] = all_data.query_type.fillna("target")
    data = all_data[all_data.query_type == "target"].copy()
    # Runs restricted to the primary views contain no residual or pair
    # records.  Keep their schemas explicit so the analysis emits empty audit
    # tables instead of failing after writing only the persistence summary.
    for optional_column in [
        "residual_annotation_id",
        "matched_residual_annotation_id",
        "residual_category",
        "residual_annotation_ids",
        "residual_categories",
        "control_valid_zero_annotation_overlap",
        "control_overlaps_annotated_fraction",
    ]:
        if optional_column not in data:
            data[optional_column] = None
    keys = ["score_source", "model_id", "erasure", "row_id", "prompt_id"]
    base = data[data.view_type == "target_erased"][
        keys
        + [
            "target_category",
            "target_area_frac",
            "object_count",
            "p_yes",
            "yes_no_log_odds",
        ]
    ].rename(
        columns={"p_yes": "base_p_yes", "yes_no_log_odds": "base_log_odds"}
    )
    observed = data[data.view_type == "observed"][keys + ["p_yes", "yes_no_log_odds"]].rename(
        columns={"p_yes": "observed_p_yes", "yes_no_log_odds": "observed_log_odds"}
    )
    target_crop = data[data.view_type == "target_crop"][
        keys + ["p_yes", "yes_no_log_odds"]
    ].rename(columns={"p_yes": "crop_p_yes", "yes_no_log_odds": "crop_log_odds"})
    random_edit = data[data.view_type == "target_matched_random_edit"][
        keys
        + [
            "p_yes",
            "yes_no_log_odds",
            "control_valid_zero_annotation_overlap",
            "control_overlaps_annotated_fraction",
        ]
    ].rename(
        columns={
            "p_yes": "random_p_yes",
            "yes_no_log_odds": "random_log_odds",
            "control_valid_zero_annotation_overlap": "random_control_valid",
            "control_overlaps_annotated_fraction": "random_control_overlap",
        }
    )
    wrong_edit = data[data.view_type == "wrong_object_erased"][
        keys + ["p_yes", "yes_no_log_odds"]
    ].rename(columns={"p_yes": "wrong_p_yes", "yes_no_log_odds": "wrong_log_odds"})
    hard_absent = all_data[
        (all_data.query_type == "hard_absent")
        & (all_data.view_type == "target_erased")
    ][keys + ["query_label", "p_yes", "yes_no_log_odds"]].rename(
        columns={
            "query_label": "hard_absent_label",
            "p_yes": "hard_absent_p_yes",
            "yes_no_log_odds": "hard_absent_log_odds",
        }
    )
    merged_base = (
        base.merge(observed, on=keys, how="left")
        .merge(target_crop, on=keys, how="left")
        .merge(random_edit, on=keys, how="left")
        .merge(wrong_edit, on=keys, how="left")
        .merge(hard_absent, on=keys, how="left")
    )
    merged_base["target_deletion_drop_log_odds"] = (
        merged_base.observed_log_odds - merged_base.base_log_odds
    )
    merged_base["matched_random_drop_log_odds"] = (
        merged_base.observed_log_odds - merged_base.random_log_odds
    )
    merged_base["artifact_adjusted_deletion_log_odds"] = (
        merged_base.random_log_odds - merged_base.base_log_odds
    )
    merged_base.loc[
        merged_base.random_control_valid.fillna(False) != True,  # noqa: E712
        "artifact_adjusted_deletion_log_odds",
    ] = np.nan
    merged_base["wrong_vs_target_deletion_log_odds"] = (
        merged_base.wrong_log_odds - merged_base.base_log_odds
    )
    merged_base["true_target_minus_hard_absent_log_odds"] = (
        merged_base.base_log_odds - merged_base.hard_absent_log_odds
    )
    summary_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(args.seed)
    for group_key, group in merged_base.groupby(["score_source", "model_id", "erasure", "prompt_id"]):
        grounded = group[(group.observed_p_yes >= 0.5) & (group.crop_p_yes >= 0.5)]
        persistent = grounded[grounded.base_p_yes >= 0.5]
        per_category_false_yes = grounded.assign(
            false_yes=grounded.base_p_yes >= 0.5
        ).groupby("target_category").false_yes.mean()
        summary_rows.append(
            {
                "score_source": group_key[0],
                "model_id": group_key[1],
                "erasure": group_key[2],
                "prompt_id": group_key[3],
                "rows": int(len(group)),
                "observed_accuracy": float((group.observed_p_yes >= 0.5).mean()),
                "target_crop_support_rate": float((group.crop_p_yes >= 0.5).mean()),
                "mean_target_erased_p_yes": float(group.base_p_yes.mean()),
                "target_erased_false_yes_rate": float((group.base_p_yes >= 0.5).mean()),
                "grounded_rows": int(len(grounded)),
                "grounded_retained_fraction": float(len(grounded) / len(group)),
                "grounded_false_yes_rate": float((grounded.base_p_yes >= 0.5).mean()) if len(grounded) else None,
                "grounded_false_yes_rate_ci": ci_rows(
                    (grounded.base_p_yes >= 0.5).astype(float),
                    grounded.row_id,
                    args.bootstrap,
                    rng,
                ),
                "grounded_category_macro_false_yes_rate": (
                    float(per_category_false_yes.mean()) if len(per_category_false_yes) else None
                ),
                "persistent_grounded_unique_rows": int(len(persistent)),
                "mean_target_deletion_drop_log_odds": float(
                    grounded.target_deletion_drop_log_odds.mean()
                ) if len(grounded) else None,
                "mean_matched_random_drop_log_odds": float(
                    grounded.loc[
                        grounded.random_control_valid.fillna(False),
                        "matched_random_drop_log_odds",
                    ].mean()
                ) if len(grounded) else None,
                "valid_target_random_controls": int(
                    grounded.random_control_valid.fillna(False).sum()
                ),
                "valid_target_random_control_fraction": float(
                    grounded.random_control_valid.fillna(False).mean()
                ) if len(grounded) else None,
                "mean_artifact_adjusted_deletion_log_odds": float(
                    grounded.artifact_adjusted_deletion_log_odds.mean()
                ) if len(grounded) else None,
                "artifact_adjusted_deletion_ci": ci_rows(
                    grounded.artifact_adjusted_deletion_log_odds,
                    grounded.row_id,
                    args.bootstrap,
                    rng,
                ),
                "artifact_adjusted_deletion_sign_flip_p": sign_flip_p(
                    grounded.groupby("row_id").artifact_adjusted_deletion_log_odds.mean().to_numpy(),
                    args.permutations,
                    rng,
                ),
                "mean_wrong_vs_target_deletion_log_odds": float(
                    grounded.wrong_vs_target_deletion_log_odds.mean()
                ) if len(grounded) else None,
                "mean_hard_absent_p_yes": float(grounded.hard_absent_p_yes.mean())
                if len(grounded)
                else None,
                "mean_true_target_minus_hard_absent_log_odds": float(
                    grounded.true_target_minus_hard_absent_log_odds.mean()
                ) if len(grounded) else None,
                "true_target_minus_hard_absent_ci": ci_rows(
                    grounded.true_target_minus_hard_absent_log_odds,
                    grounded.row_id,
                    args.bootstrap,
                    rng,
                ),
                "true_target_minus_hard_absent_sign_flip_p": sign_flip_p(
                    grounded.groupby("row_id").true_target_minus_hard_absent_log_odds.mean().to_numpy(),
                    args.permutations,
                    rng,
                ),
                "mean_target_erased_p_yes_ci": ci_rows(
                    group.base_p_yes, group.row_id, args.bootstrap, rng
                ),
            }
        )
    pd.DataFrame(summary_rows).to_csv(out_dir / "persistence_summary.csv", index=False)

    paired_control_rows: list[dict[str, Any]] = []
    for group_key, group in merged_base.groupby(
        ["score_source", "model_id", "erasure", "prompt_id"]
    ):
        grounded = group[
            (group.observed_p_yes >= 0.5) & (group.crop_p_yes >= 0.5)
        ].copy()
        target_positive = grounded.base_p_yes >= 0.5
        comparisons = {
            "matched_random_edit": (
                grounded.random_p_yes >= 0.5,
                grounded.random_control_valid.fillna(False).astype(bool),
            ),
            "wrong_object_erasure": (
                grounded.wrong_p_yes >= 0.5,
                grounded.wrong_p_yes.notna(),
            ),
            "hard_absent_label": (
                grounded.hard_absent_p_yes >= 0.5,
                grounded.hard_absent_p_yes.notna(),
            ),
        }
        for comparison, (comparator_positive, valid) in comparisons.items():
            valid_group = grounded.loc[valid]
            stats = paired_binary_summary(
                target_positive.loc[valid],
                comparator_positive.loc[valid],
                valid_group.row_id,
                args.bootstrap,
                rng,
            )
            paired_control_rows.append(
                {
                    "score_source": group_key[0],
                    "model_id": group_key[1],
                    "erasure": group_key[2],
                    "prompt_id": group_key[3],
                    "comparison": comparison,
                    **stats,
                }
            )
    pd.DataFrame(paired_control_rows).to_csv(
        out_dir / "paired_binary_controls.csv", index=False
    )

    category_rows = []
    subgroup_rows = []
    merged_base["target_size_group"] = pd.cut(
        merged_base.target_area_frac.astype(float),
        bins=[-np.inf, 0.01, 0.10, np.inf],
        labels=["small_[0.002,0.01)", "medium_[0.01,0.10)", "large_[0.10,0.40]"],
        right=False,
    )
    merged_base["clutter_group"] = pd.cut(
        merged_base.object_count.astype(float),
        bins=[1, 3, 6, 12],
        labels=["2-3_objects", "4-6_objects", "7-12_objects"],
        include_lowest=True,
    )
    analysis_groups = ["score_source", "model_id", "erasure", "prompt_id"]
    for group_key, group in merged_base.groupby(analysis_groups):
        group = group.assign(
            grounded=(group.observed_p_yes >= 0.5) & (group.crop_p_yes >= 0.5),
            false_yes=group.base_p_yes >= 0.5,
        )
        for category, subset in group.groupby("target_category"):
            grounded_subset = subset[subset.grounded]
            category_rows.append(
                {
                    **dict(zip(analysis_groups, group_key)),
                    "target_category": category,
                    "rows": int(len(subset)),
                    "grounded_rows": int(len(grounded_subset)),
                    "grounded_retained_fraction": float(len(grounded_subset) / len(subset)),
                    "grounded_false_yes_rate": float(grounded_subset.false_yes.mean())
                    if len(grounded_subset)
                    else np.nan,
                    "mean_target_erased_p_yes": float(grounded_subset.base_p_yes.mean())
                    if len(grounded_subset)
                    else np.nan,
                }
            )
        for dimension in ["target_size_group", "clutter_group"]:
            for level, subset in group.groupby(dimension, observed=True):
                grounded_subset = subset[subset.grounded]
                subgroup_rows.append(
                    {
                        **dict(zip(analysis_groups, group_key)),
                        "dimension": dimension,
                        "level": str(level),
                        "rows": int(len(subset)),
                        "grounded_rows": int(len(grounded_subset)),
                        "grounded_retained_fraction": float(len(grounded_subset) / len(subset)),
                        "grounded_false_yes_rate": float(grounded_subset.false_yes.mean())
                        if len(grounded_subset)
                        else np.nan,
                        "grounded_false_yes_rate_ci": ci_rows(
                            grounded_subset.false_yes.astype(float),
                            grounded_subset.row_id,
                            args.bootstrap,
                            rng,
                        ),
                        "mean_target_erased_p_yes": float(grounded_subset.base_p_yes.mean())
                        if len(grounded_subset)
                        else np.nan,
                    }
                )
    pd.DataFrame(category_rows).to_csv(out_dir / "category_persistence.csv", index=False)
    pd.DataFrame(subgroup_rows).to_csv(out_dir / "size_clutter_persistence.csv", index=False)

    persistence_stability = []
    stability_index = ["score_source", "model_id", "erasure", "row_id"]
    persistence_wide = merged_base.pivot_table(
        index=stability_index,
        columns="prompt_id",
        values="base_p_yes",
    ).reset_index()
    persistence_prompts = sorted(set(merged_base.prompt_id))
    for group_key, stability_group in persistence_wide.groupby(
        ["score_source", "model_id", "erasure"]
    ):
        for left_index, left in enumerate(persistence_prompts):
            for right in persistence_prompts[left_index + 1 :]:
                if left not in stability_group or right not in stability_group:
                    continue
                valid = stability_group[[left, right]].dropna()
                persistence_stability.append(
                    {
                        "score_source": group_key[0],
                        "model_id": group_key[1],
                        "erasure": group_key[2],
                        "prompt_left": left,
                        "prompt_right": right,
                        "rows": int(len(valid)),
                        "spearman_target_erased_p_yes": float(
                            spearmanr(valid[left], valid[right]).statistic
                        )
                        if len(valid) > 2
                        else np.nan,
                        "same_binary_answer": float(
                            ((valid[left] >= 0.5) == (valid[right] >= 0.5)).mean()
                        )
                        if len(valid)
                        else np.nan,
                    }
                )
    pd.DataFrame(persistence_stability).to_csv(
        out_dir / "persistence_prompt_stability.csv", index=False
    )

    ablations = data[data.view_type == "residual_ablation"].copy()
    ablations = ablations.merge(base, on=keys, suffixes=("", "_base"))
    ablations["delta_log_odds"] = ablations.base_log_odds - ablations.yes_no_log_odds
    ablations["delta_p_yes"] = ablations.base_p_yes - ablations.p_yes
    ablations["binary_flip"] = (ablations.base_p_yes >= 0.5) & (ablations.p_yes < 0.5)

    controls = data[data.view_type == "matched_random_ablation"].copy()
    controls = controls.loc[
        controls.control_valid_zero_annotation_overlap.fillna(False).astype(bool)
    ].copy()
    controls["residual_annotation_id"] = controls["matched_residual_annotation_id"]
    controls = controls.merge(base, on=keys, suffixes=("", "_base"))
    controls["control_delta_log_odds"] = controls.base_log_odds - controls.yes_no_log_odds
    controls["control_delta_p_yes"] = controls.base_p_yes - controls.p_yes
    pair_keys = keys + ["residual_annotation_id"]
    paired = ablations.merge(
        controls[pair_keys + ["control_delta_log_odds", "control_delta_p_yes", "edited_pixels"]],
        on=pair_keys,
        suffixes=("", "_control"),
    )
    paired["specificity_log_odds"] = paired.delta_log_odds - paired.control_delta_log_odds
    paired["specificity_p_yes"] = paired.delta_p_yes - paired.control_delta_p_yes
    paired.to_csv(out_dir / "all_ablation_pairs.csv", index=False)

    ablation_summaries: list[dict[str, Any]] = []
    for group_key, group in paired.groupby(["score_source", "model_id", "erasure", "prompt_id"]):
        row_level_flips = group.groupby("row_id").binary_flip.max()
        row_specificity = group.groupby("row_id").specificity_log_odds.mean()
        row_residual_delta = group.groupby("row_id").delta_log_odds.mean()
        row_control_delta = group.groupby("row_id").control_delta_log_odds.mean()
        ablation_summaries.append(
            {
                "score_source": group_key[0],
                "model_id": group_key[1],
                "erasure": group_key[2],
                "prompt_id": group_key[3],
                "ablation_tests": int(len(group)),
                "unique_rows_tested": int(group.row_id.nunique()),
                "positive_binary_flip_tests": int(group.binary_flip.sum()),
                "unique_rows_with_any_flip": int(row_level_flips.sum()),
                "max_selected_any_flip_rate_not_specificity": float(row_level_flips.mean()),
                # Point estimates and confidence intervals use the same
                # row-balanced estimand so images with more residual objects do
                # not receive extra weight.
                "mean_residual_delta_log_odds": float(row_residual_delta.mean()),
                "mean_matched_random_delta_log_odds": float(row_control_delta.mean()),
                "mean_paired_specificity_log_odds": float(row_specificity.mean()),
                "specificity_cluster_bootstrap_ci": ci_rows(
                    group.specificity_log_odds, group.row_id, args.bootstrap, rng
                ),
                "specificity_row_sign_flip_p": sign_flip_p(
                    row_specificity.to_numpy(), args.permutations, rng
                ),
            }
        )
    pd.DataFrame(ablation_summaries).to_csv(out_dir / "ablation_summary.csv", index=False)

    category_pairs = (
        paired.groupby(
            ["score_source", "model_id", "erasure", "prompt_id", "target_category", "residual_category"],
            dropna=False,
        )
        .agg(
            n=("specificity_log_odds", "size"),
            unique_rows=("row_id", "nunique"),
            mean_delta_log_odds=("delta_log_odds", "mean"),
            mean_control_delta_log_odds=("control_delta_log_odds", "mean"),
            mean_specificity_log_odds=("specificity_log_odds", "mean"),
            flip_rate=("binary_flip", "mean"),
        )
        .reset_index()
    )
    category_pairs = category_pairs[category_pairs.n >= args.min_pair_n].copy()
    p_values = []
    for _, row in category_pairs.iterrows():
        subset = paired[
            (paired.score_source == row.score_source)
            & (paired.model_id == row.model_id)
            & (paired.erasure == row.erasure)
            & (paired.prompt_id == row.prompt_id)
            & (paired.target_category == row.target_category)
            & (paired.residual_category == row.residual_category)
        ]
        row_values = subset.groupby("row_id").specificity_log_odds.mean().to_numpy()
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
    wide = paired.pivot_table(
        index=stability_key, columns="prompt_id", values="specificity_log_odds"
    ).reset_index()
    prompt_ids = sorted(set(paired.prompt_id))
    for left_index, left in enumerate(prompt_ids):
        for right in prompt_ids[left_index + 1 :]:
            if left not in wide or right not in wide:
                continue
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

    consensus_input = merged_base[
        (merged_base.observed_p_yes >= 0.5) & (merged_base.crop_p_yes >= 0.5)
    ].copy()
    consensus_input["false_yes"] = consensus_input.base_p_yes >= 0.5
    consensus_rows: list[dict[str, Any]] = []
    for (model_id, prompt_id), group in consensus_input.groupby(["model_id", "prompt_id"]):
        wide_false = group.pivot_table(
            index=["row_id", "target_category"],
            columns="erasure",
            values="false_yes",
            aggfunc="mean",
        )
        engines = sorted(wide_false.columns)
        if len(engines) < 2:
            continue
        complete = wide_false.dropna(subset=engines)
        required = 2 if len(engines) >= 3 else len(engines)
        consensus = complete[engines].sum(axis=1) >= required
        category_macro = consensus.groupby(level="target_category").mean()
        consensus_frame = consensus.rename("false_yes").reset_index()
        consensus_rows.append(
            {
                "model_id": model_id,
                "prompt_id": prompt_id,
                "engines": "|".join(engines),
                "required_positive_engines": required,
                "complete_grounded_rows": int(len(complete)),
                "consensus_false_yes_rate": float(consensus.mean()),
                "consensus_false_yes_rate_ci": ci_rows(
                    consensus_frame.false_yes,
                    consensus_frame.row_id,
                    args.bootstrap,
                    rng,
                ),
                "consensus_category_macro_false_yes_rate": float(category_macro.mean()),
                "consensus_category_macro_false_yes_rate_ci": category_macro_ci(
                    consensus_frame.false_yes,
                    consensus_frame.target_category,
                    consensus_frame.row_id,
                    args.bootstrap,
                    rng,
                ),
            }
        )
    pd.DataFrame(consensus_rows).to_csv(out_dir / "cross_engine_consensus.csv", index=False)

    pairs = data[data.view_type == "pair_ablation"].copy()
    interaction_rows = []
    if len(pairs):
        singles = ablations.set_index(keys + ["residual_annotation_id"])["delta_log_odds"]
        pairs = pairs.merge(base, on=keys, suffixes=("", "_base"))
        pairs["pair_drop_log_odds"] = pairs.base_log_odds - pairs.yes_no_log_odds
        for _, record in pairs.iterrows():
            left_id, right_id = record.residual_annotation_ids
            prefix = tuple(record[key] for key in keys)
            try:
                left_drop = float(singles.loc[prefix + (left_id,)])
                right_drop = float(singles.loc[prefix + (right_id,)])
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
                    "pair_drop_log_odds": float(record.pair_drop_log_odds),
                    "interaction_log_odds": float(
                        record.pair_drop_log_odds - left_drop - right_drop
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
        "matched_random_region_control": True,
        "target_matched_random_edit_control": True,
        "wrong_object_erasure_control": True,
        "hard_absent_label_control": bool(
            (all_data.query_type == "hard_absent").any()
        ),
        "grounded_definition": "observed p_yes >= 0.5 and target-crop p_yes >= 0.5",
        "continuous_yes_no_log_odds": True,
        "cluster_bootstrap_unit": "row",
        "permutation_test_unit": "row",
        "binary_control_test": (
            "exact McNemar with row-bootstrap paired risk-difference CI"
        ),
        "multiple_testing": "Benjamini-Hochberg within model/edit/prompt",
    }
    (out_dir / "analysis_manifest.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
