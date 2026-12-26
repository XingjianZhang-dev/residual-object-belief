#!/usr/bin/env python3
"""Held-out transfer: the object selected under one removal operator, evaluated under another.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--minimum-rank-candidates", type=int, default=3)
    return parser.parse_args()


def read_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No score rows in {path}")
    return pd.DataFrame(rows)


def bootstrap_row_mean(
    frame: pd.DataFrame,
    value: str,
    repeats: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, int]:
    row_values = (
        frame[["row_id", value]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .groupby("row_id", sort=False)[value]
        .mean()
        .to_numpy(dtype=float)
    )
    if not len(row_values):
        return float("nan"), float("nan"), float("nan"), 0
    draws = np.empty(repeats, dtype=float)
    for index in range(repeats):
        draws[index] = rng.choice(row_values, len(row_values), replace=True).mean()
    return (
        float(row_values.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
        int(len(row_values)),
    )


def exact_mcnemar(left: pd.Series, right: pd.Series) -> tuple[float, list[list[int]]]:
    left_binary = left.astype(bool).to_numpy()
    right_binary = right.astype(bool).to_numpy()
    table = [
        [
            int((~left_binary & ~right_binary).sum()),
            int((~left_binary & right_binary).sum()),
        ],
        [
            int((left_binary & ~right_binary).sum()),
            int((left_binary & right_binary).sum()),
        ],
    ]
    discordant = table[0][1] + table[1][0]
    p_value = 1.0 if discordant == 0 else float(mcnemar(table, exact=True).pvalue)
    return p_value, table


def load_method(path_string: str) -> tuple[str, pd.DataFrame]:
    path = Path(path_string)
    data = read_jsonl(path)
    methods = sorted(data.erasure.dropna().astype(str).unique())
    if len(methods) != 1:
        raise ValueError(f"Expected exactly one erasure in {path}, found {methods}")
    method = methods[0]
    data["score_source"] = str(path)
    duplicate_keys = ["row_id", "view_id", "prompt_id"]
    if data.duplicated(duplicate_keys).any():
        raise ValueError(f"Duplicate score keys in {path}")
    return method, data


def prepare_persistence(method: str, data: pd.DataFrame) -> pd.DataFrame:
    keys = ["row_id", "prompt_id"]
    observed = data[data.view_type == "observed"][
        keys + ["p_yes", "yes_no_log_odds"]
    ].rename(
        columns={"p_yes": "observed_p_yes", "yes_no_log_odds": "observed_log_odds"}
    )
    erased = data[data.view_type == "target_erased"][
        keys + ["target_category", "p_yes", "yes_no_log_odds"]
    ].rename(
        columns={"p_yes": "erased_p_yes", "yes_no_log_odds": "erased_log_odds"}
    )
    result = erased.merge(observed, on=keys, validate="one_to_one")
    result["observed_positive"] = result.observed_p_yes >= 0.5
    result["erased_positive"] = result.erased_p_yes >= 0.5
    result["method"] = method
    return result


def prepare_specificity(method: str, data: pd.DataFrame) -> pd.DataFrame:
    keys = ["row_id", "prompt_id"]
    observed = data[data.view_type == "observed"][keys + ["p_yes"]].rename(
        columns={"p_yes": "observed_p_yes"}
    )
    base = data[data.view_type == "target_erased"][keys + ["p_yes"]].rename(
        columns={"p_yes": "base_p_yes"}
    )
    residual = data[data.view_type == "residual_ablation"][
        keys + ["residual_annotation_id", "residual_category", "yes_no_log_odds"]
    ].rename(columns={"yes_no_log_odds": "residual_log_odds"})
    control_columns = keys + [
        "matched_residual_annotation_id",
        "yes_no_log_odds",
        "matched_control_valid",
    ]
    if "forbidden_overlap_frac" in data.columns:
        control_columns.append("forbidden_overlap_frac")
    control = data[data.view_type == "matched_random_ablation"][control_columns].copy()
    valid = control.matched_control_valid.fillna(False).astype(bool)
    if "forbidden_overlap_frac" in control:
        valid &= control.forbidden_overlap_frac.fillna(np.inf).astype(float) <= 1e-12
    control = control[valid].rename(
        columns={
            "matched_residual_annotation_id": "residual_annotation_id",
            "yes_no_log_odds": "control_log_odds",
        }
    )
    result = residual.merge(
        control[keys + ["residual_annotation_id", "control_log_odds"]],
        on=keys + ["residual_annotation_id"],
        validate="one_to_one",
    ).merge(base, on=keys, validate="many_to_one").merge(
        observed, on=keys, validate="many_to_one"
    )
    result["specificity"] = result.control_log_odds - result.residual_log_odds
    result["primary_eligible"] = (
        (result.observed_p_yes >= 0.5) & (result.base_p_yes >= 0.5)
    )
    result["method"] = method
    result["residual_annotation_id"] = result.residual_annotation_id.astype(int)
    return result


def deterministic_random_id(
    ids: list[int], row_id: str, prompt_id: str, left: str, right: str
) -> int:
    digest = hashlib.sha256(
        f"{row_id}:{prompt_id}:{left}:{right}:cross-erasure-random".encode()
    ).hexdigest()
    return ids[int(digest[:16], 16) % len(ids)]


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    loaded = [load_method(path) for path in args.scores]
    methods = [method for method, _ in loaded]
    if len(set(methods)) != len(methods):
        raise ValueError(f"Each score file must have a distinct erasure method: {methods}")
    persistence = pd.concat(
        [prepare_persistence(method, data) for method, data in loaded], ignore_index=True
    )
    specificity = pd.concat(
        [prepare_specificity(method, data) for method, data in loaded], ignore_index=True
    )
    persistence.to_csv(args.out_dir / "cross_erasure_persistence_rows.csv", index=False)
    specificity.to_csv(args.out_dir / "cross_erasure_specificity_pairs.csv", index=False)

    method_summaries = []
    for (method, prompt), group in persistence.groupby(["method", "prompt_id"]):
        eligible = group[group.observed_positive].copy()
        count = int(eligible.erased_positive.sum())
        total = int(len(eligible))
        lower, upper = proportion_confint(count, total, method="wilson")
        for metric in ["erased_p_yes", "erased_log_odds"]:
            point, ci_lower, ci_upper, rows = bootstrap_row_mean(
                eligible, metric, args.bootstrap, rng
            )
            method_summaries.append(
                {
                    "method": method,
                    "prompt_id": prompt,
                    "metric": f"mean_{metric}",
                    "eligible_rows": rows,
                    "point_estimate": point,
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                    "interval": "row_bootstrap",
                }
            )
        method_summaries.append(
            {
                "method": method,
                "prompt_id": prompt,
                "metric": "erased_positive_rate_given_observed_positive",
                "eligible_rows": total,
                "point_estimate": count / total if total else float("nan"),
                "ci_lower": float(lower),
                "ci_upper": float(upper),
                "interval": "Wilson",
            }
        )
    pd.DataFrame(method_summaries).to_csv(
        args.out_dir / "cross_erasure_method_summary.csv", index=False
    )

    paired_summaries = []
    for left, right in combinations(sorted(methods), 2):
        left_frame = persistence[persistence.method == left]
        right_frame = persistence[persistence.method == right]
        paired = left_frame.merge(
            right_frame,
            on=["row_id", "prompt_id"],
            suffixes=("_left", "_right"),
            validate="one_to_one",
        )
        paired = paired[paired.observed_positive_left & paired.observed_positive_right].copy()
        for prompt, group in paired.groupby("prompt_id"):
            group = group.copy()
            group["p_yes_difference"] = group.erased_p_yes_right - group.erased_p_yes_left
            group["log_odds_difference"] = (
                group.erased_log_odds_right - group.erased_log_odds_left
            )
            p_value, table = exact_mcnemar(
                group.erased_positive_left, group.erased_positive_right
            )
            p_point, p_lower, p_upper, rows = bootstrap_row_mean(
                group, "p_yes_difference", args.bootstrap, rng
            )
            l_point, l_lower, l_upper, _ = bootstrap_row_mean(
                group, "log_odds_difference", args.bootstrap, rng
            )
            correlation = spearmanr(
                group.erased_log_odds_left, group.erased_log_odds_right
            ).statistic
            paired_summaries.append(
                {
                    "left_method": left,
                    "right_method": right,
                    "prompt_id": prompt,
                    "paired_rows": rows,
                    "right_minus_left_p_yes": p_point,
                    "p_yes_difference_ci_lower": p_lower,
                    "p_yes_difference_ci_upper": p_upper,
                    "right_minus_left_log_odds": l_point,
                    "log_odds_difference_ci_lower": l_lower,
                    "log_odds_difference_ci_upper": l_upper,
                    "binary_agreement_rate": float(
                        (group.erased_positive_left == group.erased_positive_right).mean()
                    ),
                    "mcnemar_exact_p": p_value,
                    "mcnemar_table": json.dumps(table),
                    "row_spearman_log_odds": float(correlation),
                }
            )
    paired_frame = pd.DataFrame(paired_summaries)
    if len(paired_frame):
        paired_frame["mcnemar_bh_fdr_p"] = multipletests(
            paired_frame.mcnemar_exact_p, method="fdr_bh"
        )[1]
    paired_frame.to_csv(args.out_dir / "cross_erasure_paired_summary.csv", index=False)

    rank_summaries = []
    transfer_rows = []
    for left, right in combinations(sorted(methods), 2):
        left_frame = specificity[
            (specificity.method == left) & specificity.primary_eligible
        ]
        right_frame = specificity[
            (specificity.method == right) & specificity.primary_eligible
        ]
        common = left_frame.merge(
            right_frame,
            on=["row_id", "prompt_id", "residual_annotation_id"],
            suffixes=("_left", "_right"),
            validate="one_to_one",
        )
        rank_records = []
        for (row_id, prompt), group in common.groupby(["row_id", "prompt_id"]):
            if len(group) < args.minimum_rank_candidates:
                continue
            correlation = spearmanr(group.specificity_left, group.specificity_right).statistic
            left_top = int(
                group.sort_values(
                    ["specificity_left", "residual_annotation_id"],
                    ascending=[False, True],
                ).iloc[0].residual_annotation_id
            )
            right_top = int(
                group.sort_values(
                    ["specificity_right", "residual_annotation_id"],
                    ascending=[False, True],
                ).iloc[0].residual_annotation_id
            )
            rank_records.append(
                {
                    "row_id": row_id,
                    "prompt_id": prompt,
                    "candidate_count": int(len(group)),
                    "rank_spearman": float(correlation),
                    "top1_agreement": left_top == right_top,
                    "sign_agreement": float(
                        (np.sign(group.specificity_left) == np.sign(group.specificity_right)).mean()
                    ),
                }
            )
            ids = sorted(group.residual_annotation_id.astype(int).tolist())
            random_id = deterministic_random_id(ids, str(row_id), str(prompt), left, right)
            for source, target, source_column, target_column in [
                (left, right, "specificity_left", "specificity_right"),
                (right, left, "specificity_right", "specificity_left"),
            ]:
                top_id = int(
                    group.sort_values(
                        [source_column, "residual_annotation_id"],
                        ascending=[False, True],
                    ).iloc[0].residual_annotation_id
                )
                target_top = float(
                    group.loc[group.residual_annotation_id == top_id, target_column].iloc[0]
                )
                target_random = float(
                    group.loc[group.residual_annotation_id == random_id, target_column].iloc[0]
                )
                heldout_other = group.loc[
                    group.residual_annotation_id != top_id, target_column
                ]
                target_other_mean = float(heldout_other.mean())
                transfer_rows.append(
                    {
                        "row_id": row_id,
                        "prompt_id": prompt,
                        "source_method": source,
                        "heldout_method": target,
                        "candidate_count": int(len(group)),
                        "source_selected_annotation_id": top_id,
                        "random_annotation_id": random_id,
                        "source_selected_heldout_specificity": target_top,
                        "random_heldout_specificity": target_random,
                        "heldout_transfer_advantage": target_top - target_random,
                        "other_candidates_mean_heldout_specificity": target_other_mean,
                        "heldout_transfer_advantage_vs_other_candidate_mean": (
                            target_top - target_other_mean
                        ),
                    }
                )
        rank_frame = pd.DataFrame(rank_records)
        if len(rank_frame):
            for metric in ["rank_spearman", "top1_agreement", "sign_agreement"]:
                point, lower, upper, rows = bootstrap_row_mean(
                    rank_frame, metric, args.bootstrap, rng
                )
                rank_summaries.append(
                    {
                        "left_method": left,
                        "right_method": right,
                        "metric": metric,
                        "rows": rows,
                        "point_estimate": point,
                        "ci_lower": lower,
                        "ci_upper": upper,
                    }
                )
    pd.DataFrame(rank_summaries).to_csv(
        args.out_dir / "cross_erasure_driver_rank_summary.csv", index=False
    )
    transfer_frame = pd.DataFrame(transfer_rows)
    transfer_frame.to_csv(args.out_dir / "cross_erasure_driver_transfer_rows.csv", index=False)
    transfer_summaries = []
    if len(transfer_frame):
        for (source, target), group in transfer_frame.groupby(
            ["source_method", "heldout_method"]
        ):
            for metric in [
                "heldout_transfer_advantage",
                "heldout_transfer_advantage_vs_other_candidate_mean",
            ]:
                point, lower, upper, rows = bootstrap_row_mean(
                    group, metric, args.bootstrap, rng
                )
                transfer_summaries.append(
                    {
                        "source_method": source,
                        "heldout_method": target,
                        "comparison": metric,
                        "rows": rows,
                        "point_estimate": point,
                        "ci_lower": lower,
                        "ci_upper": upper,
                        "positive_direction_rate": float((group[metric] > 0).mean()),
                    }
                )
    pd.DataFrame(transfer_summaries).to_csv(
        args.out_dir / "cross_erasure_driver_transfer_summary.csv", index=False
    )

    manifest = {
        "score_files": args.scores,
        "methods": sorted(methods),
        "prompts": sorted(persistence.prompt_id.unique().tolist()),
        "bootstrap_repeats": args.bootstrap,
        "resampling_unit": "image-target row_id",
        "persistence_population": "observed p_yes >= 0.5",
        "driver_population": "observed and target-erased p_yes >= 0.5",
        "matched_control_rule": "matched_control_valid and zero annotated-object overlap",
        "rank_minimum_candidates": args.minimum_rank_candidates,
        "driver_selection_validation": "select with one editor and evaluate with another",
        "heldout_transfer_baselines": [
            "deterministic_random_candidate",
            "mean_of_all_other_candidates",
        ],
        "multiple_testing": "Benjamini-Hochberg FDR for paired persistence McNemar tests",
    }
    (args.out_dir / "cross_erasure_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
