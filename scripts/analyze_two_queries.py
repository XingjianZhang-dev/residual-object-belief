#!/usr/bin/env python
"""Verification of a removal by two queries: the existence question is put to the scene and to the edited region alone.

The object is held to be present only when both answers are affirmative. The rule has no fitted parameter. It is
evaluated on every image of a cohort, without conditioning on recognition: on the observed images, in which the object
is present (scene and crop of the target), and on the target-removed views, in which it is absent (scene and crop of the
edited region). Balanced accuracy is the mean of the two rates of correct answers.

Usage:
  python scripts/analyze_two_queries.py --region-dir $WORK/region_query --scores-dir $WORK/measurement [--scores-dir ...] \
      --rows-file data/cohorts/coco_verified_286.jsonl --verified $WORK/verification/removals/verified_removals.jsonl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from measure_region_query import PROMPTS, run_scores  # noqa: E402
from residual_belief.io import read_jsonl, write_json_atomic  # noqa: E402

CONSENSUS_OPERATORS = ("bbox_mean", "telea", "lama_modelscope", "photoreal_objectclear")


def interval(values: np.ndarray, draws: np.ndarray) -> list[float]:
    """95% percentile interval of a mean over images."""
    means = np.asarray(values, dtype=float)[draws].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def answers(run: pd.DataFrame, region: pd.DataFrame, operator: str, prompt: str) -> pd.DataFrame:
    """One row per image: the affirmative answers to the two queries before and after the removal."""
    views = run[run.prompt_id == prompt].pivot_table(index="row_id", columns="view_type", values="p_yes", aggfunc="first")
    views["edited_region"] = region[(region.erasure == operator) & (region.prompt_id == prompt)].set_index("row_id").p_yes
    views = views[["observed", "target_crop", "target_erased", "edited_region"]].dropna()
    return pd.DataFrame({"present_scene": views.observed >= 0.5, "present_region": views.target_crop >= 0.5,
                         "absent_scene": views.target_erased >= 0.5, "absent_region": views.edited_region >= 0.5})


def evaluate(frame: pd.DataFrame, draws: np.ndarray) -> dict:
    rules = {"scene": (frame.present_scene, frame.absent_scene), "region": (frame.present_region, frame.absent_region),
             "both": (frame.present_scene & frame.present_region, frame.absent_scene & frame.absent_region)}
    out: dict = {"images": int(len(frame))}
    accuracy = {}
    for name, (present, absent) in rules.items():
        accuracy[name] = ((present.astype(float) + (~absent).astype(float)) / 2).to_numpy()
        out[name] = {"affirmed_when_present": int(present.sum()), "affirmed_when_absent": int(absent.sum()),
                     "affirmed_when_present_share": float(present.mean()), "affirmed_when_absent_share": float(absent.mean()),
                     "balanced_accuracy": float(accuracy[name].mean())}
    scene, both = out["scene"]["affirmed_when_absent"], out["both"]["affirmed_when_absent"]
    out["false_affirmations_removed_share"] = (scene - both) / scene if scene else None
    out["balanced_accuracy_gain"] = float((accuracy["both"] - accuracy["scene"]).mean())
    out["balanced_accuracy_gain_ci95"] = interval(accuracy["both"] - accuracy["scene"], draws)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--region-dir", required=True, help="folder holding <model>/scores.jsonl of the edited regions")
    parser.add_argument("--scores-dir", action="append", required=True, help="folder holding <model>__<operator>/scores.jsonl (repeatable)")
    parser.add_argument("--rows-file", required=True, help="the cohort")
    parser.add_argument("--verified", required=True, help="target-removed views that no verifier flags")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261226)
    args = parser.parse_args(argv)
    folder = Path(args.region_dir)
    cohort = {row["row_id"] for row in read_jsonl(Path(args.rows_file))}
    verified = {(row["erasure"], row["row_id"]) for row in read_jsonl(Path(args.verified))}
    runs = run_scores([Path(d) for d in args.scores_dir])
    report: dict = {"rule": "present only if P(yes) >= 0.5 on the scene and on the region alone", "cells": {}, "consensus": {}, "verified_views": {}}
    for path in sorted(folder.glob("*/scores.jsonl")):
        model = path.parent.name
        region = pd.DataFrame(read_jsonl(path))
        for prompt in PROMPTS:
            frames = {}
            for (run_model, operator), run in sorted(runs.items()):
                if run_model != model:
                    continue
                frame = answers(run[run.row_id.isin(cohort)], region, operator, prompt)
                draws = np.random.default_rng(args.seed).integers(0, len(frame), size=(args.bootstrap, len(frame)))
                report["cells"][f"{model}|{operator}|{prompt}"] = evaluate(frame, draws)
                frames[operator] = frame
            if not all(operator in frames for operator in CONSENSUS_OPERATORS):
                continue
            scene = pd.DataFrame({o: frames[o].absent_scene for o in CONSENSUS_OPERATORS}).dropna().astype(bool)
            both = pd.DataFrame({o: frames[o].absent_scene & frames[o].absent_region for o in CONSENSUS_OPERATORS}).loc[scene.index].astype(bool)
            draws = np.random.default_rng(args.seed).integers(0, len(scene), size=(args.bootstrap, len(scene)))
            report["consensus"][f"{model}|{prompt}"] = {
                "images": int(len(scene)),
                **{name: {"share": float((table.sum(axis=1) >= 2).mean()), "ci95": interval((table.sum(axis=1) >= 2).to_numpy(), draws)}
                   for name, table in (("scene", scene), ("both", both))}}
            unflagged = pd.DataFrame({o: [(o, row) in verified for row in scene.index] for o in CONSENSUS_OPERATORS}, index=scene.index)
            views = int(unflagged.to_numpy().sum())
            report["verified_views"][f"{model}|{prompt}"] = {
                "views": views, "affirmed_scene": int((scene & unflagged).to_numpy().sum()), "affirmed_both": int((both & unflagged).to_numpy().sum()),
                "affirmed_scene_share": float((scene & unflagged).to_numpy().sum() / views),
                "affirmed_both_share": float((both & unflagged).to_numpy().sum() / views)}
    write_json_atomic(folder / "two_queries.json", report)
    for key, cell in report["cells"].items():
        if key.endswith("evidence_strict"):
            low, high = cell["balanced_accuracy_gain_ci95"]
            print(f"{key:58s} affirmed when absent {cell['scene']['affirmed_when_absent']:3d} -> {cell['both']['affirmed_when_absent']:3d}  "
                  f"balanced accuracy {cell['scene']['balanced_accuracy']:.3f} -> {cell['both']['balanced_accuracy']:.3f} "
                  f"gain [{low:.3f}, {high:.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
