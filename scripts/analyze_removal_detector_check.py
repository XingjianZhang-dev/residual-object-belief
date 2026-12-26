#!/usr/bin/env python3
"""Summary of the detector check of target removals.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import proportion_confint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260810)
    return parser.parse_args()


def rate_interval(values: pd.Series) -> tuple[float, float, float]:
    binary = values.astype(bool).to_numpy()
    lower, upper = proportion_confint(binary.sum(), len(binary), method="wilson")
    return float(binary.mean()), float(lower), float(upper)


def bootstrap_interval(
    values: np.ndarray,
    repeats: int,
    rng: np.random.Generator,
    statistic: str = "mean",
) -> tuple[float, float, float]:
    values = values[np.isfinite(values)]
    function = np.mean if statistic == "mean" else np.median
    draws = np.empty(repeats, dtype=float)
    for index in range(repeats):
        draws[index] = function(rng.choice(values, size=len(values), replace=True))
    return (
        float(function(values)),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for path in args.pairs:
        frame = pd.read_csv(path)
        frame["pairs_source"] = str(path)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    rng = np.random.default_rng(args.seed)
    summaries = []
    for (source, erasure), group in data.groupby(["pairs_source", "erasure"]):
        grounded = group[group.detector_grounded.astype(bool)]
        metrics = {
            "observed_detector_recall": rate_interval(group.detector_grounded),
            "erased_detection_rate_all": rate_interval(group.erased_leakage),
            "erased_detection_rate_detector_grounded": rate_interval(grounded.erased_leakage),
            "mean_detector_score_drop": bootstrap_interval(
                group.score_drop.to_numpy(dtype=float), args.bootstrap, rng, "mean"
            ),
            "median_detector_score_drop": bootstrap_interval(
                group.score_drop.to_numpy(dtype=float), args.bootstrap, rng, "median"
            ),
        }
        for metric, (point, lower, upper) in metrics.items():
            summaries.append({
                "pairs_source": source,
                "erasure": erasure,
                "rows": int(len(group)),
                "detector_grounded_rows": int(len(grounded)),
                "metric": metric,
                "point_estimate": point,
                "ci_lower": lower,
                "ci_upper": upper,
                "interval": "Wilson" if "rate" in metric or "recall" in metric else "row_bootstrap",
            })
    pd.DataFrame(summaries).to_csv(args.out_dir / "detector_audit_with_ci.csv", index=False)

    comparisons = []
    erasures = sorted(data.erasure.unique())
    for left_index, left in enumerate(erasures):
        for right in erasures[left_index + 1:]:
            left_frame = data[data.erasure == left][
                ["row_id", "erased_leakage", "score_drop"]
            ].drop_duplicates("row_id")
            right_frame = data[data.erasure == right][
                ["row_id", "erased_leakage", "score_drop"]
            ].drop_duplicates("row_id")
            paired = left_frame.merge(right_frame, on="row_id", suffixes=("_left", "_right"))
            left_leak = paired.erased_leakage_left.astype(bool)
            right_leak = paired.erased_leakage_right.astype(bool)
            table = np.array([
                [int((~left_leak & ~right_leak).sum()), int((~left_leak & right_leak).sum())],
                [int((left_leak & ~right_leak).sum()), int((left_leak & right_leak).sum())],
            ])
            score_difference = (
                paired.score_drop_right - paired.score_drop_left
            ).to_numpy(dtype=float)
            point, lower, upper = bootstrap_interval(
                score_difference, args.bootstrap, rng, "mean"
            )
            comparisons.append({
                "left_erasure": left,
                "right_erasure": right,
                "paired_rows": int(len(paired)),
                "right_minus_left_erased_detection_rate": float(
                    right_leak.mean() - left_leak.mean()
                ),
                "mcnemar_exact_p": float(mcnemar(table, exact=True).pvalue),
                "mcnemar_table": json.dumps(table.tolist()),
                "right_minus_left_mean_score_drop": point,
                "score_drop_difference_ci_lower": lower,
                "score_drop_difference_ci_upper": upper,
            })
    pd.DataFrame(comparisons).to_csv(
        args.out_dir / "detector_erasure_paired_comparison.csv", index=False
    )
    manifest = {
        "pair_files": args.pairs,
        "rows": int(data.row_id.nunique()),
        "erasures": erasures,
        "rate_interval": "Wilson 95%",
        "continuous_interval": "row bootstrap 95%",
        "bootstrap_repeats": args.bootstrap,
        "edit_method_comparison": "paired by row_id; exact McNemar for leakage",
    }
    (args.out_dir / "detector_analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
