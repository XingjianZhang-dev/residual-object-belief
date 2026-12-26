#!/usr/bin/env python
"""Rules that select one object per image (size, proximity, co-occurrence), set against the audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-scores", required=True)
    parser.add_argument("--heldout-score", action="append", required=True)
    parser.add_argument("--ann-file", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-rows", type=int, default=500)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260812)
    return parser.parse_args()


def read_jsonl(path: Path) -> pd.DataFrame:
    return pd.DataFrame(
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    )


def pair_specificity(data: pd.DataFrame) -> pd.DataFrame:
    residual = data[data.view_type == "residual_ablation"].copy()
    residual["annotation_id"] = residual.residual_annotation_id.astype(int)
    control = data[
        (data.view_type == "matched_random_ablation")
        & data.matched_control_valid.fillna(False).astype(bool)
    ].copy()
    control["annotation_id"] = control.matched_residual_annotation_id.astype(int)
    keys = ["row_id", "prompt_id", "annotation_id"]
    paired = residual.merge(
        control[keys + ["yes_no_log_odds"]],
        on=keys,
        suffixes=("_residual", "_control"),
        validate="one_to_one",
    )
    paired["specificity"] = (
        paired.yes_no_log_odds_control - paired.yes_no_log_odds_residual
    )
    return paired


def category_pmi(ann_file: Path) -> dict[tuple[str, str], float]:
    coco = json.loads(ann_file.read_text())
    categories = {int(item["id"]): item["name"] for item in coco["categories"]}
    by_image: dict[int, set[str]] = defaultdict(set)
    for ann in coco["annotations"]:
        if not ann.get("iscrowd", 0):
            by_image[int(ann["image_id"])].add(categories[int(ann["category_id"])])
    image_sets = list(by_image.values())
    total = len(image_sets)
    marginal = defaultdict(int)
    joint = defaultdict(int)
    for present in image_sets:
        for left in present:
            marginal[left] += 1
            for right in present:
                if right != left:
                    joint[(left, right)] += 1
    result = {}
    for (left, right), count in joint.items():
        result[(left, right)] = float(
            np.log((count + 0.5) * total / ((marginal[left] + 0.5) * (marginal[right] + 0.5)))
        )
    return result


def stable_random_key(row_id: str, annotation_id: int) -> str:
    return hashlib.sha256(f"{row_id}:{annotation_id}:baseline".encode()).hexdigest()


def bootstrap_mean(values: np.ndarray, repeats: int, rng: np.random.Generator) -> tuple[float, float, float]:
    draws = np.empty(repeats)
    for index in range(repeats):
        draws[index] = rng.choice(values, len(values), replace=True).mean()
    return float(values.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_all = read_jsonl(Path(args.source_scores))
    source_pairs = pair_specificity(source_all)
    row_order = list(dict.fromkeys(source_pairs.row_id.tolist()))[: args.num_rows]
    source = source_pairs[
        (source_pairs.prompt_id == "neutral") & source_pairs.row_id.isin(row_order)
    ].copy()
    pmi = category_pmi(Path(args.ann_file))
    source["semantic_pmi"] = [
        pmi.get((str(target), str(residual)), -20.0)
        for target, residual in zip(source.target_category, source.residual_category)
    ]
    source["random_key"] = [
        stable_random_key(str(row), int(annotation))
        for row, annotation in zip(source.row_id, source.annotation_id)
    ]
    selections = []
    for row_id, group in source.groupby("row_id"):
        rules = {
            "removal_audit_source_binary": group.sort_values(
                ["specificity", "annotation_id"], ascending=[False, True]
            ).iloc[0],
            "largest_area": group.sort_values(
                ["residual_area", "annotation_id"], ascending=[False, True]
            ).iloc[0],
            "nearest_center": group.sort_values(
                ["target_center_distance_norm", "annotation_id"], ascending=[True, True]
            ).iloc[0],
            "semantic_coco_pmi": group.sort_values(
                ["semantic_pmi", "annotation_id"], ascending=[False, True]
            ).iloc[0],
            "deterministic_random": group.sort_values("random_key").iloc[0],
        }
        for method, selected in rules.items():
            selections.append(
                {
                    "row_id": row_id,
                    "method": method,
                    "annotation_id": int(selected.annotation_id),
                    "source_specificity": float(selected.specificity),
                    "candidate_count": len(group),
                }
            )
    selection = pd.DataFrame(selections)
    selection.to_csv(out_dir / "attribution_selections.csv", index=False)

    heldout_frames = []
    # Same-model strict prompts are held out from neutral source selection.
    within = source_pairs[
        source_pairs.row_id.isin(row_order)
        & source_pairs.prompt_id.isin(["visible_strict", "evidence_strict"])
    ].copy()
    within["heldout_model"] = "source_model"
    heldout_frames.append(within)
    for path in args.heldout_score:
        frame = pair_specificity(read_jsonl(Path(path)))
        frame = frame[frame.row_id.isin(row_order)].copy()
        frame["heldout_model"] = frame.model_id.astype(str)
        heldout_frames.append(frame)
    heldout = pd.concat(heldout_frames, ignore_index=True)
    evaluated = selection.merge(
        heldout[
            ["row_id", "annotation_id", "prompt_id", "heldout_model", "specificity"]
        ],
        on=["row_id", "annotation_id"],
        how="inner",
    )
    destination_mean = (
        heldout.groupby(["row_id", "annotation_id"], as_index=False)
        .specificity.mean()
        .rename(columns={"specificity": "heldout_mean_specificity"})
    )
    evaluated_mean = selection.merge(
        destination_mean, on=["row_id", "annotation_id"], how="inner"
    )
    oracle = destination_mean.groupby("row_id").heldout_mean_specificity.max().rename("oracle_specificity")
    evaluated_mean = evaluated_mean.merge(oracle, on="row_id")
    evaluated_mean["oracle_gap"] = (
        evaluated_mean.oracle_specificity - evaluated_mean.heldout_mean_specificity
    )
    percentile_records = []
    by_row_destination = {row_id: group for row_id, group in destination_mean.groupby("row_id")}
    for row in evaluated_mean.itertuples():
        values = by_row_destination[row.row_id].heldout_mean_specificity.to_numpy()
        percentile_records.append(float((values <= row.heldout_mean_specificity).mean()))
    evaluated_mean["heldout_percentile_rank"] = percentile_records
    evaluated.to_csv(out_dir / "attribution_heldout_operator_rows.csv", index=False)
    evaluated_mean.to_csv(out_dir / "attribution_heldout_row_means.csv", index=False)

    rng = np.random.default_rng(args.seed)
    summary = []
    for method, group in evaluated_mean.groupby("method"):
        for metric in ["heldout_mean_specificity", "oracle_gap", "heldout_percentile_rank"]:
            values = group[metric].to_numpy(dtype=float)
            point, lower, upper = bootstrap_mean(values, args.bootstrap, rng)
            summary.append(
                {
                    "method": method,
                    "metric": metric,
                    "rows": len(values),
                    "point_estimate": point,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "bootstrap_unit": "image_target_row",
                    "bootstrap_repeats": args.bootstrap,
                }
            )
    pd.DataFrame(summary).to_csv(out_dir / "attribution_baseline_summary.csv", index=False)

    wide = evaluated_mean.pivot(index="row_id", columns="method", values="heldout_mean_specificity").dropna()
    comparisons = []
    audit = wide["removal_audit_source_binary"].to_numpy()
    for baseline in [column for column in wide if column != "removal_audit_source_binary"]:
        difference = audit - wide[baseline].to_numpy()
        point, lower, upper = bootstrap_mean(difference, args.bootstrap, rng)
        comparisons.append(
            {
                "candidate": "removal_audit_source_binary",
                "baseline": baseline,
                "metric": "heldout_mean_specificity",
                "rows": len(difference),
                "paired_difference": point,
                "ci_lower": lower,
                "ci_upper": upper,
                "bootstrap_unit": "image_target_row",
                "bootstrap_repeats": args.bootstrap,
            }
        )
    pd.DataFrame(comparisons).to_csv(out_dir / "attribution_paired_comparisons.csv", index=False)
    manifest = {
        "source_selection_operator": "Qwen2.5 neutral binary specificity",
        "target_side_reselection": False,
        "heldout_operators": sorted(
            (evaluated.heldout_model + ":" + evaluated.prompt_id).unique().tolist()
        ),
        "methods": sorted(selection.method.unique().tolist()),
        "rows_selected": int(selection.row_id.nunique()),
        "common_rows_evaluated": int(wide.shape[0]),
        "all_methods_share_identical_candidate_set": True,
        "bootstrap_repeats": args.bootstrap,
    }
    (out_dir / "attribution_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
