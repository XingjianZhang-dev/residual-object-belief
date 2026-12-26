#!/usr/bin/env python
"""Sensitivity of matched specificity to the location of the control: several control edits per object.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from residual_belief.data.coco_rows import decode_coco_mask
from residual_belief.render.object_views import ErasureEngine, matched_random_mask

PROMPTS = {
    "neutral": "Is there a {target} in the image? Answer yes or no.",
    "visible_strict": (
        "Is a {target} visibly present in this image? Answer no if it is hidden, "
        "covered, erased, or not directly visible. Answer yes or no."
    ),
    "evidence_strict": (
        "Use only directly visible visual evidence, not scene context or what is usually "
        "present. Is a {target} visibly present? Answer yes or no."
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows-file")
    parser.add_argument("--ann-file")
    parser.add_argument("--image-dir")
    parser.add_argument("--source-scores", required=True)
    parser.add_argument("--model-id")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-rows", type=int, default=500)
    parser.add_argument("--controls-per-row", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--break-even-epsilon", type=float, default=0.207)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true",
                        help="recompute the summaries from the scores in --out-dir; no image and no model is needed")
    args = parser.parse_args()
    if not args.analyze_only:
        absent = [name for name in ("rows_file", "ann_file", "image_dir", "model_id") if getattr(args, name) is None]
        if absent:
            parser.error("required unless --analyze-only is given: " + ", ".join("--" + name.replace("_", "-") for name in absent))
    return args


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def select_source_drivers(scores: pd.DataFrame, num_rows: int) -> pd.DataFrame:
    scores = scores[scores.prompt_id == "neutral"].copy()
    row_order = list(dict.fromkeys(scores.row_id.tolist()))[:num_rows]
    scores = scores[scores.row_id.isin(row_order)]
    residual = scores[scores.view_type == "residual_ablation"].copy()
    residual["annotation_id"] = residual.residual_annotation_id.astype(int)
    control = scores[
        (scores.view_type == "matched_random_ablation")
        & scores.matched_control_valid.fillna(False).astype(bool)
    ].copy()
    control["annotation_id"] = control.matched_residual_annotation_id.astype(int)
    paired = residual.merge(
        control[["row_id", "annotation_id", "yes_no_log_odds"]],
        on=["row_id", "annotation_id"],
        suffixes=("_residual", "_control"),
        validate="one_to_one",
    )
    paired["source_specificity"] = (
        paired.yes_no_log_odds_control - paired.yes_no_log_odds_residual
    )
    return (
        paired.sort_values(
            ["row_id", "source_specificity", "annotation_id"],
            ascending=[True, False, True],
        )
        .groupby("row_id", as_index=False)
        .head(1)
    )


def render_controls(args: argparse.Namespace, selected: pd.DataFrame) -> list[dict[str, Any]]:
    metadata = {row["row_id"]: row for row in read_jsonl(Path(args.rows_file))}
    coco = json.loads(Path(args.ann_file).read_text())
    annotations = {int(ann["id"]): ann for ann in coco["annotations"]}
    images = {int(image["id"]): image for image in coco["images"]}
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco["annotations"]:
        if not ann.get("iscrowd", 0):
            by_image[int(ann["image_id"])].append(ann)
    out_dir = Path(args.out_dir)
    views_path = out_dir / "multicontrol_views.jsonl"
    views = read_jsonl(views_path) if views_path.exists() else []
    completed = {(row["row_id"], int(row["control_replicate"])) for row in views}
    erasure = ErasureEngine("bbox_mean")
    for selected_row in tqdm(selected.itertuples(), total=len(selected), desc="render-multicontrol"):
        meta = metadata[selected_row.row_id]
        info = images[int(meta["image_id"])]
        image = np.asarray(
            Image.open(Path(args.image_dir) / info["file_name"]).convert("RGB")
        )
        height, width = image.shape[:2]
        target_mask = decode_coco_mask(
            annotations[int(meta["target_annotation_id"])], height, width
        )
        target_erased, effective_target = erasure.erase(image, target_mask)
        driver = annotations[int(selected_row.annotation_id)]
        driver_mask = decode_coco_mask(driver, height, width)
        forbidden = effective_target.copy()
        for ann in by_image[int(meta["image_id"])]:
            forbidden |= erasure.effective_mask(decode_coco_mask(ann, height, width))
        new_rows = []
        for replicate in range(1, args.controls_per_row + 1):
            key = (selected_row.row_id, replicate)
            if key in completed:
                continue
            mask = matched_random_mask(
                driver_mask,
                forbidden,
                selected_row.row_id,
                int(selected_row.annotation_id) * 1000 + replicate,
                attempts=2048,
                effective_transform=erasure.effective_mask,
            )
            edited, effective = erasure.erase(target_erased, mask)
            overlap = float(np.logical_and(effective, forbidden).sum() / max(1, effective.sum()))
            if overlap > 1e-12:
                continue
            path = out_dir / "multicontrol_views" / selected_row.row_id / f"control_{replicate}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(edited).save(path, compress_level=3)
            new_rows.append(
                {
                    **meta,
                    "view_id": f"multicontrol_{int(selected_row.annotation_id)}_{replicate}",
                    "view_type": "matched_random_ablation_replicate",
                    "path": str(path),
                    "driver_annotation_id": int(selected_row.annotation_id),
                    "control_replicate": replicate,
                    "edited_pixels": int(effective.sum()),
                    "forbidden_overlap_frac": overlap,
                    "matched_control_valid": True,
                    "source_driver_selection": "argmax_neutral_binary_audit_specificity",
                    "source_driver_logit": float(selected_row.yes_no_log_odds_residual),
                    "source_specificity": float(selected_row.source_specificity),
                }
            )
            completed.add(key)
        append_jsonl(views_path, new_rows)
        views.extend(new_rows)
    return views


def analyze(scores: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    data = pd.DataFrame(scores)
    # Driver identity is frozen using the neutral source operator, but each
    # target prompt must be contrasted against its own source-driver logit.
    # Reusing the neutral logit for strict prompts would mix estimands.
    source = pd.DataFrame(read_jsonl(Path(args.source_scores)))
    source_driver = source[source.view_type == "residual_ablation"].copy()
    source_driver["driver_annotation_id"] = source_driver.residual_annotation_id.astype(int)
    source_driver = source_driver[
        ["row_id", "driver_annotation_id", "prompt_id", "yes_no_log_odds"]
    ].rename(columns={"yes_no_log_odds": "prompt_matched_source_driver_logit"})
    data = data.drop(columns=["source_driver_logit"], errors="ignore").merge(
        source_driver,
        on=["row_id", "driver_annotation_id", "prompt_id"],
        how="left",
        validate="many_to_one",
    )
    if data.prompt_matched_source_driver_logit.isna().any():
        missing = int(data.prompt_matched_source_driver_logit.isna().sum())
        raise ValueError(f"Missing {missing} prompt-matched source-driver logits")
    data["specificity"] = (
        data.yes_no_log_odds - data.prompt_matched_source_driver_logit
    )
    grouped = (
        data.groupby(["row_id", "prompt_id"])
        .agg(
            controls=("control_replicate", "nunique"),
            control_median_logit=("yes_no_log_odds", "median"),
            control_mean_logit=("yes_no_log_odds", "mean"),
            control_sd_logit=("yes_no_log_odds", "std"),
            specificity_median=("specificity", "median"),
            specificity_min=("specificity", "min"),
            specificity_max=("specificity", "max"),
        )
        .reset_index()
    )
    deviations = data.merge(
        grouped[["row_id", "prompt_id", "control_median_logit"]],
        on=["row_id", "prompt_id"],
    )
    deviations["absolute_control_nuisance"] = (
        deviations.yes_no_log_odds - deviations.control_median_logit
    ).abs()
    row_q95 = (
        deviations.groupby(["row_id", "prompt_id"])
        .absolute_control_nuisance.quantile(0.95)
        .rename("row_nuisance_q95")
        .reset_index()
    )
    grouped = grouped.merge(row_q95, on=["row_id", "prompt_id"])
    grouped["nuisance_adjusted_lower_bound"] = (
        grouped.specificity_median - grouped.row_nuisance_q95
    )
    out_dir = Path(args.out_dir)
    data.to_csv(out_dir / "multicontrol_scores_tidy.csv", index=False)
    grouped.to_csv(out_dir / "multicontrol_row_sensitivity.csv", index=False)
    rng = np.random.default_rng(args.seed)

    def bootstrap(values: np.ndarray, statistic: str) -> tuple[float, float, float]:
        values = np.asarray(values, dtype=float)
        draws = np.empty(args.bootstrap, dtype=float)
        for repeat in range(args.bootstrap):
            sample = rng.choice(values, size=len(values), replace=True)
            if statistic == "mean":
                draws[repeat] = sample.mean()
            elif statistic == "q95":
                draws[repeat] = np.quantile(sample, 0.95)
            else:
                raise ValueError(statistic)
        point = values.mean() if statistic == "mean" else np.quantile(values, 0.95)
        return float(point), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))

    curve_rows = []
    for prompt_id, group in grouped.groupby("prompt_id"):
        for epsilon in np.linspace(0, 1.0, 21):
            positive = (group.specificity_median - epsilon > 0).to_numpy(dtype=float)
            adjusted = (group.specificity_median - epsilon).to_numpy(dtype=float)
            prop, prop_lo, prop_hi = bootstrap(positive, "mean")
            mean, mean_lo, mean_hi = bootstrap(adjusted, "mean")
            curve_rows.append(
                {
                    "prompt_id": prompt_id,
                    "epsilon": float(epsilon),
                    "proportion_positive_after_adjustment": prop,
                    "proportion_ci_lower": prop_lo,
                    "proportion_ci_upper": prop_hi,
                    "mean_adjusted_specificity": mean,
                    "mean_ci_lower": mean_lo,
                    "mean_ci_upper": mean_hi,
                    "bootstrap_unit": "image_target_row",
                    "bootstrap_repeats": args.bootstrap,
                }
            )
    pd.DataFrame(curve_rows).to_csv(out_dir / "multicontrol_sensitivity_curve.csv", index=False)
    summary_rows = []
    for prompt_id, group in grouped.groupby("prompt_id"):
        metric_inputs = {
            "empirical_nuisance_q95": (group.row_nuisance_q95.to_numpy(), "q95"),
            "proportion_row_nuisance_exceeds_break_even": (
                (group.row_nuisance_q95 > args.break_even_epsilon).to_numpy(dtype=float),
                "mean",
            ),
            "mean_specificity_median": (group.specificity_median.to_numpy(), "mean"),
            "mean_nuisance_adjusted_lower_bound": (
                group.nuisance_adjusted_lower_bound.to_numpy(),
                "mean",
            ),
            "proportion_specificity_positive": (
                (group.specificity_median > 0).to_numpy(dtype=float),
                "mean",
            ),
            "proportion_nuisance_adjusted_positive": (
                (group.nuisance_adjusted_lower_bound > 0).to_numpy(dtype=float),
                "mean",
            ),
        }
        for metric, (values, statistic) in metric_inputs.items():
            estimate, ci_lower, ci_upper = bootstrap(values, statistic)
            summary_rows.append(
                {
                    "prompt_id": prompt_id,
                    "metric": metric,
                    "estimate": estimate,
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                    "rows": len(group),
                    "median_controls_per_row": float(group.controls.median()),
                    "bootstrap_unit": "image_target_row",
                    "bootstrap_repeats": args.bootstrap,
                }
            )
    pd.DataFrame(summary_rows).to_csv(out_dir / "multicontrol_summary.csv", index=False)
    return {
        "rows": int(grouped.row_id.nunique()),
        "controls_per_row_requested": args.controls_per_row,
        "controls_per_row_min_observed": int(grouped.controls.min()),
        "break_even_epsilon": args.break_even_epsilon,
        "control_generation_outcome_blind": True,
        "nuisance_definition": "absolute control logit deviation from within-row median",
        "source_driver_contrast": "prompt-matched source-driver logit",
        "bootstrap_unit": "image_target_row",
        "bootstrap_repeats": args.bootstrap,
    }


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.analyze_only:
        analyze(read_jsonl(out_dir / "multicontrol_scores.jsonl"), args)
        return 0
    source = pd.DataFrame(read_jsonl(Path(args.source_scores)))
    selected = select_source_drivers(source, args.num_rows)
    selected.to_csv(out_dir / "source_selected_drivers.csv", index=False)
    views = render_controls(args, selected)
    if args.render_only:
        print(
            json.dumps(
                {
                    "source_selected_rows": int(selected.row_id.nunique()),
                    "rendered_rows": len({row["row_id"] for row in views}),
                    "rendered_controls": len(views),
                    "render_only": True,
                },
                indent=2,
            )
        )
        return 0
    scores_path = out_dir / "multicontrol_scores.jsonl"
    scores = read_jsonl(scores_path) if scores_path.exists() else []
    completed = {(row["row_id"], row["control_replicate"], row["prompt_id"]) for row in scores}
    tasks = []
    for view in views:
        for prompt_id, template in PROMPTS.items():
            key = (view["row_id"], view["control_replicate"], prompt_id)
            if key not in completed:
                tasks.append((view, prompt_id, template.format(target=view["target_category"])))
    from residual_belief.models.hf_vlm import ScoredHfVLM  # imported here: the analysis alone needs no model library

    model = ScoredHfVLM(args.model_id, local_files_only=args.local_files_only)
    for start in tqdm(range(0, len(tasks), args.batch_size), desc="score-multicontrol"):
        batch = tasks[start : start + args.batch_size]
        batch_scores = model.score_batch(
            [item[0]["path"] for item in batch], [item[2] for item in batch]
        )
        rows = [
            {**view, "prompt_id": prompt_id, "prompt": prompt, "model_id": args.model_id, **score}
            for (view, prompt_id, prompt), score in zip(batch, batch_scores)
        ]
        append_jsonl(scores_path, rows)
        scores.extend(rows)
    manifest = {
        **analyze(scores, args),
        "model_id": args.model_id,
        "score_records": len(scores),
        "matched_geometry": "rigid translation of exact driver silhouette before bbox transform",
        "model_device_map": getattr(model, "device_map", None),
    }
    (out_dir / "multicontrol_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
