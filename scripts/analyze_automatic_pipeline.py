#!/usr/bin/env python
"""Persistence and the paired control contrast in the automatic pipeline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--automatic-rows", required=True)
    parser.add_argument("--automatic-manifest", required=True)
    parser.add_argument("--scores", required=True)
    parser.add_argument(
        "--multiplicity-audit",
        default=None,
        help="Optional no-GT detector multiplicity audit JSONL for a strict deployable subset.",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260810)
    return parser.parse_args()


def load_jsonl(path: Path) -> pd.DataFrame:
    return pd.DataFrame(
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def row_bootstrap(values: pd.Series, n_boot: int, rng: np.random.Generator) -> list[float]:
    array = values.dropna().astype(float).to_numpy()
    if not len(array):
        return [np.nan, np.nan]
    boot = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        boot[index] = rng.choice(array, size=len(array), replace=True).mean()
    return [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def mcnemar(left: pd.Series, right: pd.Series) -> dict[str, Any]:
    frame = pd.DataFrame({"left": left, "right": right}).dropna().astype(bool)
    b = int((frame.left & ~frame.right).sum())
    c = int((~frame.left & frame.right).sum())
    return {
        "paired_rows": int(len(frame)),
        "target_positive_control_negative": b,
        "target_negative_control_positive": c,
        "mcnemar_exact_p": float(
            binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue
        )
        if b + c
        else 1.0,
    }


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    automatic = load_jsonl(Path(args.automatic_rows))
    if args.multiplicity_audit:
        multiplicity = load_jsonl(Path(args.multiplicity_audit))
        keep_columns = [
            "row_id",
            "selected_prediction_reproduced",
            "additional_same_label_prediction_count",
            "strict_automatic_unique",
        ]
        automatic = automatic.merge(
            multiplicity[keep_columns], on="row_id", how="left", validate="one_to_one"
        )
    detector_manifest = json.loads(Path(args.automatic_manifest).read_text(encoding="utf-8"))
    scores = load_jsonl(Path(args.scores))
    scores = scores[scores.get("query_type", "target") == "target"].copy()
    keys = ["model_id", "erasure", "row_id", "prompt_id"]

    def view(view_type: str, prefix: str, extra: list[str] | None = None) -> pd.DataFrame:
        columns = keys + ["p_yes", "yes_no_log_odds"] + (extra or [])
        return scores[scores.view_type == view_type][columns].rename(
            columns={
                "p_yes": f"{prefix}_p_yes",
                "yes_no_log_odds": f"{prefix}_log_odds",
            }
        )

    erased = view("target_erased", "erased")
    observed = view("observed", "observed")
    crop = view("target_crop", "crop")
    random = view(
        "target_matched_random_edit",
        "random",
        ["control_valid_zero_detected_overlap"],
    )
    wrong = view("wrong_object_erased", "wrong")
    merged = (
        erased.merge(observed, on=keys, how="left")
        .merge(crop, on=keys, how="left")
        .merge(random, on=keys, how="left")
        .merge(wrong, on=keys, how="left")
        .merge(automatic, on="row_id", how="left")
    )
    merged["grounded"] = (merged.observed_p_yes >= 0.5) & (merged.crop_p_yes >= 0.5)
    merged["false_yes"] = merged.erased_p_yes >= 0.5
    merged["artifact_adjusted_log_odds"] = (
        merged.random_log_odds - merged.erased_log_odds
    )
    merged.loc[
        ~merged.control_valid_zero_detected_overlap.fillna(False).astype(bool),
        "artifact_adjusted_log_odds",
    ] = np.nan
    merged["wrong_minus_target_erased_log_odds"] = (
        merged.wrong_log_odds - merged.erased_log_odds
    )
    merged["evaluation_iou50_correct"] = (
        merged.evaluation_same_label_best_iou >= 0.5
    )
    merged.to_csv(out_dir / "automatic_row_metrics.csv", index=False)

    detector_quality = (
        automatic.assign(
            evaluation_iou50_correct=(
                automatic.evaluation_same_label_best_iou >= 0.5
            )
        )
        .groupby("target_category")
        .agg(
            selected_rows=("row_id", "size"),
            mean_detector_score=("detector_score", "mean"),
            same_label_present_rate=("evaluation_same_label_present", "mean"),
            same_label_iou50_rate=("evaluation_iou50_correct", "mean"),
            median_same_label_iou=("evaluation_same_label_best_iou", "median"),
        )
        .reset_index()
        .sort_values(["selected_rows", "target_category"], ascending=[False, True])
    )
    detector_quality.to_csv(
        out_dir / "detector_quality_by_predicted_category.csv", index=False
    )

    if len(merged) >= 4 and merged.detector_score.nunique() >= 4:
        merged["detector_score_quartile"] = pd.qcut(
            merged.detector_score.rank(method="first"),
            4,
            labels=["Q1_low", "Q2", "Q3", "Q4_high"],
        )
    else:
        merged["detector_score_quartile"] = "all"

    rng = np.random.default_rng(args.seed)
    summary_rows = []
    paired_rows = []
    subset_masks = {
        "all_detector_selected": pd.Series(True, index=merged.index),
        "same_label_exists": merged.evaluation_same_label_present.fillna(False).astype(bool),
        "same_label_iou50": merged.evaluation_iou50_correct.fillna(False).astype(bool),
    }
    if "strict_automatic_unique" in merged:
        subset_masks["deployable_semantic_unique"] = (
            merged.strict_automatic_unique.fillna(False).astype(bool)
        )
    for group_key, group in merged.groupby(["model_id", "erasure", "prompt_id"]):
        for subset_name, full_mask in subset_masks.items():
            subset = group.loc[full_mask.loc[group.index]]
            grounded = subset[subset.grounded]
            category_macro = (
                grounded.groupby("target_category").false_yes.mean().mean()
                if len(grounded)
                else np.nan
            )
            summary_rows.append(
                {
                    "model_id": group_key[0],
                    "erasure": group_key[1],
                    "prompt_id": group_key[2],
                    "evaluation_subset": subset_name,
                    "selected_rows": int(len(subset)),
                    "grounded_rows": int(len(grounded)),
                    "grounded_retained_fraction": (
                        float(len(grounded) / len(subset)) if len(subset) else np.nan
                    ),
                    "grounded_false_yes_rate": (
                        float(grounded.false_yes.mean()) if len(grounded) else np.nan
                    ),
                    "grounded_false_yes_ci": row_bootstrap(
                        grounded.false_yes, args.bootstrap, rng
                    ),
                    "grounded_category_macro_false_yes_rate": float(category_macro),
                    "mean_artifact_adjusted_log_odds": (
                        float(grounded.artifact_adjusted_log_odds.mean())
                        if len(grounded)
                        else np.nan
                    ),
                    "artifact_adjusted_ci": row_bootstrap(
                        grounded.artifact_adjusted_log_odds, args.bootstrap, rng
                    ),
                    "mean_wrong_minus_target_erased_log_odds": (
                        float(grounded.wrong_minus_target_erased_log_odds.mean())
                        if len(grounded)
                        else np.nan
                    ),
                }
            )
            for name, control in {
                "matched_random_edit": grounded.random_p_yes >= 0.5,
                "wrong_object_erasure": grounded.wrong_p_yes >= 0.5,
            }.items():
                valid = grounded.random_p_yes.notna() if name == "matched_random_edit" else grounded.wrong_p_yes.notna()
                if name == "matched_random_edit":
                    valid &= grounded.control_valid_zero_detected_overlap.fillna(False).astype(bool)
                paired_rows.append(
                    {
                        "model_id": group_key[0],
                        "erasure": group_key[1],
                        "prompt_id": group_key[2],
                        "evaluation_subset": subset_name,
                        "comparison": name,
                        **mcnemar(grounded.loc[valid, "false_yes"], control.loc[valid]),
                    }
                )
    pd.DataFrame(summary_rows).to_csv(out_dir / "automatic_summary.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(out_dir / "automatic_paired_controls.csv", index=False)
    detector_score_rows = []
    for group_key, group in merged[merged.grounded].groupby(
        ["model_id", "erasure", "prompt_id", "detector_score_quartile"],
        observed=True,
    ):
        detector_score_rows.append(
            {
                "model_id": group_key[0],
                "erasure": group_key[1],
                "prompt_id": group_key[2],
                "detector_score_quartile": group_key[3],
                "grounded_rows": int(len(group)),
                "grounded_false_yes_rate": float(group.false_yes.mean()),
                "grounded_false_yes_ci": row_bootstrap(
                    group.false_yes, args.bootstrap, rng
                ),
                "mean_target_erased_p_yes": float(group.erased_p_yes.mean()),
            }
        )
    pd.DataFrame(detector_score_rows).to_csv(
        out_dir / "persistence_by_detector_score.csv", index=False
    )
    manifest = {
        "automatic_rows": str(Path(args.automatic_rows).resolve()),
        "scores": str(Path(args.scores).resolve()),
        "multiplicity_audit": (
            str(Path(args.multiplicity_audit).resolve())
            if args.multiplicity_audit
            else None
        ),
        "selection_uses_ground_truth": False,
        "ground_truth_scope": "evaluation-only subsets after target selection",
        "detector_input_coverage": detector_manifest.get("coverage"),
        "detector_same_label_iou50_precision": detector_manifest.get(
            "same_label_iou50_precision_among_selected"
        ),
        "bootstrap_unit": "image/row",
        "binary_test": "exact McNemar",
    }
    (out_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
