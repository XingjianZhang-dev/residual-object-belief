#!/usr/bin/env python
"""Adjacency-matched controls restricted to the objects that extend beyond the target's rectangle.

An object whose edit lies wholly within the target's rectangle changes no pixel once the target has been replaced,
so its adjacent-control specificity is zero by construction. The script separates these objects from the others
and reports the specificity of each group. The summary is written to ``inside.json`` in the run directory.

Usage:
  python scripts/analyze_adjacent_controls_beyond_target.py --run-dir data/attribution/coco_2000/box__adjacent_controls
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from residual_belief import analysis  # noqa: E402
from residual_belief.io import read_jsonl  # noqa: E402

MODELS = ["qwen25vl7b", "llava_ov7b", "internvl35_8b", "qwen3vl32b"]
KEYS = ["row_id", "residual_annotation_id"]
SEED, RESAMPLES = 20261225, 2000


def estimate(frame: pd.DataFrame, value: str) -> dict:
    """Image-weighted mean of a column with a percentile interval from a bootstrap over images."""
    per_image = frame.groupby("row_id")[value].mean().to_numpy()
    rng = np.random.default_rng(SEED)
    boot = per_image[rng.integers(0, len(per_image), size=(RESAMPLES, len(per_image)))].mean(axis=1)
    return {"mean": round(float(per_image.mean()), 3),
            "ci95": [round(float(np.quantile(boot, 0.025)), 3), round(float(np.quantile(boot, 0.975)), 3)],
            "images": int(len(per_image)), "objects": int(len(frame))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run-dir", required=True, help="run directory of attribute_adjacent_controls.py")
    parser.add_argument("--placements", default=str(ROOT / "data" / "placements" / "controls_adjacent" / "placements.jsonl"))
    parser.add_argument("--prompt", default="neutral")
    parser.add_argument("--out", default=None, help="output file (default: <run-dir>/inside.json)")
    args = parser.parse_args()
    run = Path(args.run_dir)
    placements = pd.DataFrame(read_jsonl(args.placements))
    placements = placements[placements.valid].copy()
    placements["inside"] = placements.source_target_overlap >= 0.999 * placements.source_area
    result = {"objects_with_adjacent_control": int(len(placements)),
              "wholly_inside_target_rectangle": int(placements.inside.sum()),
              "images_with_such_objects": int(placements[placements.inside].row_id.nunique()), "models": {}}
    for model in MODELS:
        rows = read_jsonl(run / f"scores_{model}.jsonl")
        if not rows:
            continue
        scores = pd.DataFrame(rows).drop_duplicates(["row_id", "view_id", "prompt_id"], keep="last")
        far = analysis.specificity_pairs(scores, "matched_random_ablation", args.prompt).rename(columns={"specificity_log_odds": "s_far"})
        adjacent = analysis.specificity_pairs(scores, "adjacent_ablation", args.prompt).rename(columns={"specificity_log_odds": "s_adj"})
        adjacent = adjacent.merge(placements[KEYS + ["inside"]], on=KEYS, how="inner").dropna(subset=["s_adj"])
        both = adjacent.merge(far[KEYS + ["s_far"]], on=KEYS, how="inner").dropna(subset=["s_far"])
        persisting, same = adjacent[adjacent.primary_eligible], both[both.primary_eligible]
        beyond = persisting[~persisting.inside]
        result["models"][model] = {
            "persisting_objects": int(len(persisting)), "persisting_inside": int(persisting.inside.sum()),
            "persisting_exact_zero": int((persisting.s_adj == 0).sum()),
            "exact_zero_inside": int(((persisting.s_adj == 0) & persisting.inside).sum()),
            "inside|adjacent|persisting": estimate(persisting[persisting.inside], "s_adj") if persisting.inside.sum() else None,
            "beyond|adjacent|persisting": estimate(beyond, "s_adj"),
            "beyond|adjacent|not_persisting": estimate(adjacent[(~adjacent.primary_eligible) & (~adjacent.inside)], "s_adj"),
            "beyond|same_objects|s_adj": estimate(same[~same.inside], "s_adj"),
            "beyond|same_objects|s_far": estimate(same[~same.inside], "s_far"),
            "inside|same_objects|s_far": estimate(same[same.inside], "s_far") if same.inside.sum() else None,
            "beyond_share_positive": round(float((beyond.s_adj > 0).mean()), 3),
            "beyond_median": round(float(beyond.s_adj.median()), 3),
        }
        print(model, json.dumps(result["models"][model]))
    with open(args.out or run / "inside.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
