#!/usr/bin/env python
"""Held-out transfer of the selected object across models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", action="append", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prompt", action="append")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--permutations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--random-candidates", default=None,
                        help="CSV with the random candidate of every image, prompt and ordered pair of models; "
                             "without it the candidate is drawn from a hash of the image and the two model names")
    return parser.parse_args()


def read_jsonl(path: Path) -> pd.DataFrame:
    return pd.DataFrame(
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_effects(path: str, prompts: list[str]) -> pd.DataFrame:
    data = read_jsonl(Path(path))
    data = data[data.prompt_id.isin(prompts)].copy()
    model_names = data.model_id.unique()
    if len(model_names) != 1:
        raise ValueError(f"Expected one model in {path}, found {model_names}")
    keys = ["row_id", "prompt_id"]
    base = data[data.view_type == "target_erased"][keys + ["yes_no_log_odds", "p_yes"]].rename(
        columns={"yes_no_log_odds": "base_logit", "p_yes": "base_p_yes"}
    )
    observed = data[data.view_type == "observed"][keys + ["p_yes"]].rename(
        columns={"p_yes": "observed_p_yes"}
    )
    residual = data[data.view_type == "residual_ablation"].merge(base, on=keys).merge(
        observed, on=keys
    )
    residual["residual_annotation_id"] = residual.residual_annotation_id.astype(int)
    residual["delta"] = residual.base_logit - residual.yes_no_log_odds
    control = data[
        (data.view_type == "matched_random_ablation")
        & data.matched_control_valid.fillna(False).astype(bool)
    ].merge(base, on=keys)
    control["residual_annotation_id"] = control.matched_residual_annotation_id.astype(int)
    control["control_delta"] = control.base_logit - control.yes_no_log_odds
    effects = residual.merge(
        control[keys + ["residual_annotation_id", "control_delta"]],
        on=keys + ["residual_annotation_id"],
        validate="one_to_one",
    )
    effects["specificity"] = effects.delta - effects.control_delta
    effects["primary_eligible"] = (
        (effects.observed_p_yes >= 0.5) & (effects.base_p_yes >= 0.5)
    )
    effects["model"] = str(model_names[0])
    effects["score_source"] = path
    return effects[
        [
            "row_id",
            "prompt_id",
            "residual_annotation_id",
            "target_category",
            "residual_category",
            "model",
            "score_source",
            "delta",
            "control_delta",
            "specificity",
            "primary_eligible",
        ]
    ]


def deterministic_random_id(
    group: pd.DataFrame, row_id: str, source: str, target: str
) -> int:
    ids = sorted(group.residual_annotation_id.astype(int).unique())
    digest = hashlib.sha256(f"{row_id}:{source}:{target}:random".encode()).hexdigest()
    return ids[int(digest[:16], 16) % len(ids)]


def bootstrap_mean_ci(values: np.ndarray, n: int, rng: np.random.Generator) -> list[float]:
    values = values[np.isfinite(values)]
    if not len(values):
        return [float("nan"), float("nan")]
    means = np.array([rng.choice(values, len(values), replace=True).mean() for _ in range(n)])
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def sign_flip_p(
    values: np.ndarray, n: int, rng: np.random.Generator, chunk_size: int = 1000
) -> float:
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan")
    observed = abs(float(values.mean()))
    exceedances = 0
    completed = 0
    while completed < n:
        size = min(chunk_size, n - completed)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(size, len(values)))
        permuted = np.abs((signs * values[None, :]).mean(axis=1))
        exceedances += int(np.count_nonzero(permuted >= observed - 1e-15))
        completed += size
    return float((exceedances + 1) / (n + 1))


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = args.prompt or ["neutral", "visible_strict", "evidence_strict"]
    effects = pd.concat(
        [
            prepare_effects(
                path,
                prompts,
            )
            for path in args.scores
        ],
        ignore_index=True,
    )
    effects.to_csv(out_dir / "crossmodel_effects.csv", index=False)
    models = sorted(effects.model.unique())
    if len(models) != len(args.scores):
        raise ValueError(
            f"Expected one distinct model per score file; files={len(args.scores)}, "
            f"models={len(models)}"
        )
    rng = np.random.default_rng(args.seed)
    frozen = None
    if args.random_candidates:
        table = pd.read_csv(args.random_candidates, dtype={"row_id": str})
        frozen = {(r.row_id, r.prompt_id, r.source_model, r.heldout_target_model): int(r.residual_annotation_id)
                  for r in table.itertuples()}
    summaries = []
    transfer_records = []
    for source_model in models:
        for target_model in models:
            if source_model == target_model:
                continue
            for prompt in sorted(effects.prompt_id.unique()):
                source = effects[
                    (effects.model == source_model)
                    & effects.primary_eligible
                    & effects.prompt_id.eq(prompt)
                ].copy()
                target = effects[
                    (effects.model == target_model) & effects.prompt_id.eq(prompt)
                ].copy()
                common = source.merge(
                    target,
                    on=["row_id", "prompt_id", "residual_annotation_id"],
                    suffixes=("_source", "_target"),
                )
                common = common[common.primary_eligible_target]
                if not len(common):
                    continue
                top = (
                    common.sort_values(
                        ["row_id", "specificity_source", "residual_annotation_id"],
                        ascending=[True, False, True],
                    )
                    .groupby("row_id", as_index=False)
                    .head(1)
                    .copy()
                )
                random_ids = {
                    row_id: (frozen[(str(row_id), prompt, source_model, target_model)] if frozen is not None
                             else deterministic_random_id(group, f"{row_id}:{prompt}", source_model, target_model))
                    for row_id, group in common.groupby("row_id")
                }
                random_rows = common[
                    [
                        int(annotation_id) == random_ids[row_id]
                        for row_id, annotation_id in zip(
                            common.row_id, common.residual_annotation_id
                        )
                    ]
                ][["row_id", "specificity_target"]].rename(
                    columns={"specificity_target": "random_target_specificity"}
                )
                other_means = []
                for _, record in top.iterrows():
                    other = common[
                        common.row_id.eq(record.row_id)
                        & common.residual_annotation_id.ne(record.residual_annotation_id)
                    ]
                    other_means.append(float(other.specificity_target.mean()))
                top = top.merge(random_rows, on="row_id")
                top["other_candidates_mean_target_specificity"] = other_means
                top["heldout_transfer_advantage"] = (
                    top.specificity_target - top.random_target_specificity
                )
                top["heldout_transfer_advantage_vs_other_candidate_mean"] = (
                    top.specificity_target
                    - top.other_candidates_mean_target_specificity
                )
                top["source_model"] = source_model
                top["target_model"] = target_model
                transfer_records.append(top)
                row_correlations = []
                for _, group in common.groupby("row_id"):
                    if (
                        len(group) >= 3
                        and group.specificity_source.nunique() > 1
                        and group.specificity_target.nunique() > 1
                    ):
                        row_correlations.append(
                            spearmanr(
                                group.specificity_source, group.specificity_target
                            ).statistic
                        )
                advantage = top.heldout_transfer_advantage.to_numpy(dtype=float)
                mean_advantage = top[
                    "heldout_transfer_advantage_vs_other_candidate_mean"
                ].to_numpy(dtype=float)
                summaries.append(
                    {
                        "source_model": source_model,
                        "heldout_target_model": target_model,
                        "prompt_id": prompt,
                        "rows": int(top.row_id.nunique()),
                        "source_selected_target_mean_specificity": float(
                            top.specificity_target.mean()
                        ),
                        "random_residual_target_mean_specificity": float(
                            top.random_target_specificity.mean()
                        ),
                        "heldout_transfer_advantage": float(np.nanmean(advantage)),
                        "heldout_transfer_advantage_bootstrap_ci": bootstrap_mean_ci(
                            advantage, args.bootstrap, rng
                        ),
                        "heldout_transfer_advantage_sign_flip_p": sign_flip_p(
                            advantage, args.permutations, rng
                        ),
                        "heldout_transfer_advantage_vs_other_candidate_mean": float(
                            np.nanmean(mean_advantage)
                        ),
                        "heldout_transfer_advantage_vs_other_candidate_mean_bootstrap_ci": (
                            bootstrap_mean_ci(mean_advantage, args.bootstrap, rng)
                        ),
                        "heldout_transfer_advantage_vs_other_candidate_mean_sign_flip_p": (
                            sign_flip_p(mean_advantage, args.permutations, rng)
                        ),
                        "heldout_positive_direction_rate": float(
                            (top.specificity_target > 0).mean()
                        ),
                        "mean_within_row_rank_spearman": float(
                            np.nanmean(row_correlations)
                        )
                        if row_correlations
                        else None,
                        "rows_with_rank_correlation": len(row_correlations),
                    }
                )
    summary_frame = pd.DataFrame(summaries)
    summary_frame["heldout_transfer_advantage_bh_fdr_q"] = multipletests(
        summary_frame.heldout_transfer_advantage_sign_flip_p.to_numpy(),
        method="fdr_bh",
    )[1]
    summary_frame[
        "heldout_transfer_advantage_vs_other_candidate_mean_bh_fdr_q"
    ] = multipletests(
        summary_frame[
            "heldout_transfer_advantage_vs_other_candidate_mean_sign_flip_p"
        ].to_numpy(),
        method="fdr_bh",
    )[1]
    expected_keys = {
        (source, target, prompt)
        for source in models
        for target in models
        if source != target
        for prompt in prompts
    }
    actual_keys = {
        (row["source_model"], row["heldout_target_model"], row["prompt_id"])
        for row in summaries
    }
    if actual_keys != expected_keys or len(actual_keys) != len(summaries):
        raise ValueError(
            "Incomplete or duplicate cross-model comparisons: "
            f"expected={len(expected_keys)}, actual={len(actual_keys)}"
        )
    summary_frame.to_json(
        out_dir / "crossmodel_transfer_summary.jsonl", orient="records", lines=True
    )
    if transfer_records:
        pd.concat(transfer_records, ignore_index=True).to_csv(
            out_dir / "crossmodel_transfer_rows.csv", index=False
        )
    manifest = {
        "valid": True,
        "models": models,
        "model_count": len(models),
        "prompts": prompts,
        "ordered_heldout_model_pairs": len(models) * (len(models) - 1),
        "ordered_model_prompt_comparisons": len(summaries),
        "all_expected_model_prompt_comparisons_present": True,
        "score_files": args.scores,
        "score_file_sha256": {
            path: sha256(Path(path)) for path in args.scores
        },
        "bootstrap_repeats": args.bootstrap,
        "sign_flip_permutations": args.permutations,
        "multiple_testing": (
            "Benjamini-Hochberg across all ordered model-prompt comparisons, "
            "separately for random and mean-other-candidate baselines"
        ),
        "seed": args.seed,
        "selection_and_evaluation_models_disjoint": True,
        "random_residual_baseline": True,
        "mean_other_candidate_baseline": True,
        "matched_controls_require_zero_annotated_object_overlap": True,
        "max_selection_used_as_within_model_specificity": False,
    }
    (out_dir / "crossmodel_transfer_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
