#!/usr/bin/env python
"""Matched specificity under geometric and statistics-matched controls for one run.

Usage:
  python scripts/analyze_attribution.py --run-dir $WORK/attribution/qwen25vl7b_bbox --model-tag qwen25vl7b
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief import analysis  # noqa: E402
from residual_belief.io import read_jsonl, write_json_atomic  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--model-tag", default="qwen25vl7b")
    parser.add_argument("--prompt", default="neutral")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--permutations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--allow-missing-gpu-quality", action="store_true")
    parser.add_argument("--subset-file", default=str(Path(__file__).resolve().parents[1] / "data" / "cohorts" / "coco_2000_subset_500.txt"),
                        help="row ids of the 500-image subset, reported beside the primary cohort")
    parser.add_argument("--common-cohort", action="store_true",
                        help="a run on the 500-image common cohort: report the control types named by --controls")
    parser.add_argument("--controls", default="geometric,localstat")
    args = parser.parse_args(argv)
    if args.common_cohort:
        return common_cohort(args)
    run = Path(args.run_dir)
    scores = pd.DataFrame(read_jsonl(run / f"scores_{args.model_tag}.jsonl"))
    quality = pd.DataFrame(read_jsonl(run / "quality.jsonl"))
    gpu_path = run / "quality_gpu.jsonl"
    measures = list(analysis.QUALITY_MEASURES)
    if gpu_path.exists():
        quality = quality.merge(pd.DataFrame(read_jsonl(gpu_path)), on=["row_id", "view_id"], how="left")
    elif args.allow_missing_gpu_quality:
        measures = [m for m in measures if m not in {"ring_lpips", "feature_drift"}]
    else:
        raise SystemExit("quality_gpu.jsonl missing; run scripts/measure_edit_quality.py first")
    covariates = [f"d_{m}" for m in measures] + ["d_log_edit_area"]
    summary: dict = {"prompt": args.prompt, "measures": measures}
    for name, view_type in [("geometric", "matched_random_ablation"), ("localstat", "localstat_ablation")]:
        pairs = analysis.specificity_pairs(scores, view_type, args.prompt)
        pairs = analysis.attach_quality_differences(pairs, quality, measures)
        pairs.to_csv(run / f"pairs_{name}_{args.model_tag}.csv", index=False)
        summary[name] = {
            "all_outcome_blind": analysis.population_specificity(pairs, args.bootstrap, args.permutations, args.seed),
            "primary_persistent_grounded": analysis.population_specificity(
                pairs[pairs.primary_eligible], args.bootstrap, args.permutations, args.seed),
            "intercept": analysis.intercept_regression(pairs, covariates, args.bootstrap, args.seed),
            "mean_abs_quality_difference": {c: float(pairs[c].abs().mean()) for c in covariates},
        }
        subset_path = Path(args.subset_file) if args.subset_file else None
        if subset_path is not None and subset_path.exists():
            subset_ids = set(subset_path.read_text().split())
            sub = pairs[pairs.row_id.isin(subset_ids)]
            if sub.row_id.nunique() >= 20:
                summary[name]["subset500"] = {
                    "all_outcome_blind": analysis.population_specificity(sub, args.bootstrap, args.permutations, args.seed),
                    "intercept": analysis.intercept_regression(sub, covariates, args.bootstrap, args.seed),
                }
            else:  # too few subset images in this run (e.g. a test run on a handful of rows)
                summary[name]["subset500"] = {"images": int(sub.row_id.nunique()), "pairs": int(len(sub))}
        if name == "localstat":
            removals = scores[(scores.view_type == "residual_ablation") & (scores.prompt_id == args.prompt)]
            n_objects = int(removals[["row_id", "residual_annotation_id"]].drop_duplicates().shape[0])
            summary["localstat_coverage"] = {"surviving_objects_scored": n_objects, "with_localstat_pair": int(len(pairs)),
                                             "share": (len(pairs) / n_objects) if n_objects else float("nan")}
    write_json_atomic(run / f"summary_{args.model_tag}.json", summary)
    print(json.dumps({"localstat_coverage": summary["localstat_coverage"],
                      **{c: summary[c]["all_outcome_blind"] for c in ("geometric", "localstat")}}, indent=2, default=str))
    return 0


VIEW_TYPE = {"geometric": "matched_random_ablation", "localstat": "localstat_ablation"}


def common_cohort(args: argparse.Namespace) -> int:
    """Specificity and the intercept regression for the requested control types only."""
    run = Path(args.run_dir)
    scores = pd.DataFrame(read_jsonl(run / f"scores_{args.model_tag}.jsonl"))
    quality = pd.DataFrame(read_jsonl(run / "quality.jsonl"))
    measures = list(analysis.QUALITY_MEASURES)
    gpu_path = run / "quality_gpu.jsonl"
    if gpu_path.exists():
        quality = quality.merge(pd.DataFrame(read_jsonl(gpu_path)), on=["row_id", "view_id"], how="left")
    else:
        measures = [m for m in measures if m not in {"ring_lpips", "feature_drift"}]
    covariates = [f"d_{m}" for m in measures] + ["d_log_edit_area"]
    summary: dict = {"prompt": args.prompt, "measures": measures,
                     "erasure": sorted(scores.erasure.dropna().unique().tolist()) if "erasure" in scores else None}
    for name in [c.strip() for c in args.controls.split(",") if c.strip()]:
        pairs = analysis.specificity_pairs(scores, VIEW_TYPE[name], args.prompt)
        if pairs.empty:
            summary[name] = {"pairs": 0}
            continue
        pairs = analysis.attach_quality_differences(pairs, quality, measures)
        pairs.to_csv(run / f"pairs_{name}_{args.model_tag}.csv", index=False)
        summary[name] = {
            "all_outcome_blind": analysis.population_specificity(pairs, args.bootstrap, args.permutations, args.seed),
            "primary_persistent_grounded": analysis.population_specificity(
                pairs[pairs.primary_eligible], args.bootstrap, args.permutations, args.seed),
            "intercept": analysis.intercept_regression(pairs, covariates, args.bootstrap, args.seed),
            "mean_abs_quality_difference": {c: float(pairs[c].abs().mean()) for c in covariates},
        }
    write_json_atomic(run / f"summary_{args.model_tag}.json", summary)
    print(json.dumps({k: (v["all_outcome_blind"] if isinstance(v, dict) and "all_outcome_blind" in v else v)
                      for k, v in summary.items()}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
