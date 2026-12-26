#!/usr/bin/env python
r"""Persistence for every model and operator, the consensus across operators, and the test of the
deletion effect under one chosen operator across models.

Usage:
  python scripts/analyze_persistence.py --measurement-dir $WORK/measurement --rows-file data/cohorts/coco_verified_286.jsonl \
      --compared-operator photoreal_objectclear
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief import analysis, stages  # noqa: E402
from residual_belief.io import read_jsonl, write_json_atomic  # noqa: E402

# Conditions that every run satisfies.
MIN_COMPLETE_FRACTION = 0.98   # at most 2% of the verified images without a target-removed score
MIN_AUDIT_AGREEMENT = 0.95     # first-token score vs generated answer, per run


def run_checks(files: list[Path], scores: pd.DataFrame, strict_ids: set[str]) -> dict:
    """Completeness and generation-audit agreement of every run of one model."""
    checks: dict = {}
    removed = scores[(scores.view_type == "target_erased") & (scores.prompt_id == "evidence_strict")
                     & (scores.query_type.fillna("target") == "target") & (scores.row_id.isin(strict_ids))]
    for f in files:
        operator = f.parent.name.split("__", 1)[1]
        manifest = f.parent / "run_manifest.json"
        agreement = json.loads(manifest.read_text()).get("generation_score_agreement") if manifest.exists() else None
        complete = removed[removed.erasure == operator].row_id.nunique() / len(strict_ids)
        checks[operator] = {
            "complete_fraction": complete,
            "generation_audit_agreement": agreement,
            "pass": bool(complete >= MIN_COMPLETE_FRACTION and agreement is not None and agreement >= MIN_AUDIT_AGREEMENT),
        }
    return checks
# Operators applied to the whole 500-image COCO subset; their consensus is reported beside that of all operators.
FULL_SUBSET_OPERATORS = {
    "qwen25vl7b": ("bbox_mean", "lama_modelscope", "telea"),
    "llava_ov7b": ("bbox_mean", "telea"),
    "internvl35_8b": ("bbox_mean", "telea"),
}


def run_operator_analysis(files: list[Path], rows_file: str, out: Path, n_boot: int, n_perm: int) -> None:
    cmd = [sys.executable, str(stages.measurement_analysis_script())]
    for f in files:
        cmd += ["--scores", str(f)]
    cmd += ["--rows-file", rows_file, "--out-dir", str(out), "--bootstrap", str(n_boot), "--permutations", str(n_perm)]
    subprocess.run(cmd, check=True)


def strict_majority(scores: pd.DataFrame, prompt: str) -> dict:
    data = scores[(scores.query_type.fillna("target") == "target") & (scores.prompt_id == prompt)]
    piv = data.pivot_table(index=["row_id", "erasure"], columns="view_type", values="p_yes", aggfunc="first").reset_index()
    piv = piv[(piv.observed >= 0.5) & (piv.target_crop >= 0.5)]
    wide = piv.pivot_table(index="row_id", columns="erasure", values="target_erased", aggfunc="first").dropna()
    k = wide.shape[1]
    positive = (wide >= 0.5).sum(axis=1)
    rate = float((positive > k / 2).mean()) if len(wide) else float("nan")
    return {"operators": list(wide.columns), "complete_grounded_rows": int(len(wide)),
            "strict_majority_rate": rate, "strict_majority_count": int((positive > k / 2).sum())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--measurement-dir", required=True)
    parser.add_argument("--rows-file", required=True)
    parser.add_argument("--compared-operator", required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--permutations", type=int, default=20000)
    args = parser.parse_args(argv)
    measurement_dir = Path(args.measurement_dir)
    runs: dict[str, list[Path]] = {}
    for scores in sorted(measurement_dir.glob("*/scores.jsonl")):
        model = scores.parent.name.split("__")[0]
        runs.setdefault(model, []).append(scores)
    report: dict = {"compared_operator": args.compared_operator, "models": {}}
    strict_ids = {row["row_id"] for row in read_jsonl(Path(args.rows_file))}
    for model, files in runs.items():
        out = measurement_dir / f"analysis_{model}"
        run_operator_analysis(files, args.rows_file, out, args.bootstrap, args.permutations)
        persistence = pd.read_csv(out / "persistence_summary.csv")
        consensus = pd.read_csv(out / "cross_engine_consensus.csv")
        scores = pd.concat([pd.DataFrame(read_jsonl(f)) for f in files], ignore_index=True)
        if "query_type" not in scores:
            scores["query_type"] = "target"
        entry: dict = {"operators": sorted(persistence.erasure.unique().tolist()), "per_operator": {}, "consensus": {}}
        for _, row in persistence.iterrows():
            entry["per_operator"].setdefault(row.erasure, {})[row.prompt_id] = {
                "grounded_rows": int(row.grounded_rows),
                "persistence": float(row.grounded_false_yes_rate),
                "persistence_ci": json.loads(row.grounded_false_yes_rate_ci),
                "artifact_adjusted_effect": float(row.mean_artifact_adjusted_deletion_log_odds),
                "artifact_adjusted_ci": json.loads(row.artifact_adjusted_deletion_ci),
                "artifact_adjusted_sign_flip_p": float(row.artifact_adjusted_deletion_sign_flip_p),
            }
        for _, row in consensus.iterrows():
            entry["consensus"][row.prompt_id] = {
                "operators": row.engines, "required": int(row.required_positive_engines),
                "complete_grounded_rows": int(row.complete_grounded_rows),
                "rate": float(row.consensus_false_yes_rate), "ci": json.loads(row.consensus_false_yes_rate_ci),
                "strict_majority": strict_majority(scores, row.prompt_id),
            }
        ev = entry["per_operator"]
        compared = ev.get(args.compared_operator, {}).get("evidence_strict")
        box = ev.get("bbox_mean", {}).get("evidence_strict")
        if compared and box:
            entry["compared_operator_test"] = {
                "persistence_minus_box": compared["persistence"] - box["persistence"],
                "sign_flip_p": compared["artifact_adjusted_sign_flip_p"],
            }
        operators = FULL_SUBSET_OPERATORS.get(model, ())
        subset = [f for f in files if f.parent.name.split("__", 1)[1] in operators]
        if operators and len(subset) == len(operators):
            out_subset = measurement_dir / f"analysis_{model}_full_subset_operators"
            run_operator_analysis(subset, args.rows_file, out_subset, args.bootstrap, args.permutations)
            row = pd.read_csv(out_subset / "cross_engine_consensus.csv").query("prompt_id == 'evidence_strict'").iloc[0]
            entry["consensus_full_subset_operators"] = [int(round(row.consensus_false_yes_rate * row.complete_grounded_rows)),
                                                        int(row.complete_grounded_rows)]
        entry["run_checks"] = run_checks(files, scores, strict_ids)
        report["models"][model] = entry
    # Holm's adjustment of the sign-flip p-values across the models that have the compared operator.
    raw_p = {m: e["per_operator"][args.compared_operator]["evidence_strict"]["artifact_adjusted_sign_flip_p"]
             for m, e in report["models"].items()
             if "evidence_strict" in e["per_operator"].get(args.compared_operator, {})}
    adjusted = analysis.holm(raw_p) if raw_p else {}
    for model, entry in report["models"].items():
        if "compared_operator_test" in entry:
            entry["compared_operator_test"]["holm_adjusted_p"] = adjusted[model]
    write_json_atomic(measurement_dir / "report.json", report)
    print(json.dumps({m: {"compared_operator_test": e.get("compared_operator_test"), "run_checks": e.get("run_checks")}
                      for m, e in report["models"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
