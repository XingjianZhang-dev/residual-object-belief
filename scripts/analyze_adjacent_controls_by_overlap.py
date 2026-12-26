#!/usr/bin/env python
"""Adjacency-matched controls on the objects that admit both controls.

For every model and prompt of a run of ``scripts/attribute_adjacent_controls.py``, the matched specificity of the
same objects is taken against the distant control and against the adjacent control, in the images whose removed
target remains affirmed. The summary is written to ``distribution.json`` in the run directory.

Usage:
  python scripts/analyze_adjacent_controls_by_overlap.py --run-dir data/attribution/coco_2000/box__adjacent_controls
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from residual_belief import analysis  # noqa: E402
from residual_belief.io import read_jsonl  # noqa: E402

MODELS = ["qwen25vl7b", "llava_ov7b", "internvl35_8b", "qwen3vl32b"]
KEYS = ["row_id", "residual_annotation_id"]
SEED, RESAMPLES = 20261225, 2000


def image_mean_ci(frame: pd.DataFrame, value: str) -> tuple[float, list[float]]:
    """Image-weighted mean of a column with a percentile interval from a bootstrap over images."""
    per_image = frame.groupby("row_id")[value].mean().to_numpy()
    rng = np.random.default_rng(SEED)
    boot = per_image[rng.integers(0, len(per_image), size=(RESAMPLES, len(per_image)))].mean(axis=1)
    return round(float(per_image.mean()), 3), [round(float(np.quantile(boot, 0.025)), 3), round(float(np.quantile(boot, 0.975)), 3)]


def ratio_ci(frame: pd.DataFrame) -> tuple[float, list[float]]:
    """Ratio of the adjacent-control to the distant-control specificity, resampled over images."""
    per_image = frame.groupby("row_id")[["s_far", "s_adj"]].mean().to_numpy()
    rng = np.random.default_rng(SEED)
    index = rng.integers(0, len(per_image), size=(RESAMPLES, len(per_image)))
    ratio = per_image[index, 1].mean(axis=1) / per_image[index, 0].mean(axis=1)
    point = per_image[:, 1].mean() / per_image[:, 0].mean()
    return round(float(point), 3), [round(float(np.quantile(ratio, 0.025)), 3), round(float(np.quantile(ratio, 0.975)), 3)]


def summarize(scores: pd.DataFrame, prompt: str) -> dict:
    far = analysis.specificity_pairs(scores, "matched_random_ablation", prompt)
    adjacent = analysis.specificity_pairs(scores, "adjacent_ablation", prompt)
    both = (far[KEYS + ["specificity_log_odds", "primary_eligible"]].rename(columns={"specificity_log_odds": "s_far"})
            .merge(adjacent[KEYS + ["specificity_log_odds"]].rename(columns={"specificity_log_odds": "s_adj"}), on=KEYS, how="inner")
            .dropna(subset=["s_far", "s_adj"]))
    same = both[both.primary_eligible]
    values = adjacent[adjacent.primary_eligible].dropna(subset=["specificity_log_odds"]).specificity_log_odds
    top = same.s_adj.sort_values(ascending=False).head(max(1, len(same) // 10)).sum()
    return {
        "adj_persisting_objects": int(len(values)), "adj_share_pos": round(float((values > 0).mean()), 3),
        "adj_median": round(float(values.median()), 3),
        "adj_q25_q75": [round(float(values.quantile(0.25)), 3), round(float(values.quantile(0.75)), 3)],
        "same_objects": int(len(same)), "same_images": int(same.row_id.nunique()),
        "same_s_adj": image_mean_ci(same, "s_adj"), "same_s_far": image_mean_ci(same, "s_far"), "same_ratio": ratio_ci(same),
        "same_far_share_pos": round(float((same.s_far > 0).mean()), 3), "same_far_median": round(float(same.s_far.median()), 3),
        "same_adj_share_pos": round(float((same.s_adj > 0).mean()), 3), "same_adj_median": round(float(same.s_adj.median()), 3),
        "img_share_adj_pos": round(float((same.groupby("row_id").s_adj.mean() > 0).mean()), 3),
        "img_share_far_pos": round(float((same.groupby("row_id").s_far.mean() > 0).mean()), 3),
        "top10pct_objects_share_of_sum_adj": round(float(top / same.s_adj.sum()), 3) if same.s_adj.sum() != 0 else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run-dir", required=True, help="run directory of attribute_adjacent_controls.py")
    parser.add_argument("--out", default=None, help="output file (default: <run-dir>/distribution.json)")
    args = parser.parse_args()
    run = Path(args.run_dir)
    result = {}
    for model in MODELS:
        rows = read_jsonl(run / f"scores_{model}.jsonl")
        if not rows:
            continue
        scores = pd.DataFrame(rows).drop_duplicates(["row_id", "view_id", "prompt_id"], keep="last")
        for prompt in sorted(scores.prompt_id.unique()):
            result[f"{model}|{prompt}"] = summarize(scores, prompt)
            print(model, prompt, json.dumps(result[f"{model}|{prompt}"]))
    with open(args.out or run / "distribution.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
