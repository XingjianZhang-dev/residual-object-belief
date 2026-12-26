#!/usr/bin/env python
"""Calibration and discrimination of the yes/no score on views with and without the target.

Usage:
  python scripts/analyze_calibration.py --measurement-dir $WORK/measurement --out-dir $WORK/calibration [--verified $WORK/verification/verified_removals.jsonl]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief.io import read_jsonl, write_json_atomic  # noqa: E402

PRESENT = {"observed", "target_crop", "target_matched_random_edit", "wrong_object_erased"}
ABSENT = {"target_erased"}


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def calibration(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            gap = abs(p[sel].mean() - y[sel].mean())
            ece += sel.mean() * gap
            table.append({"bin": [float(edges[b]), float(edges[b + 1])], "n": int(sel.sum()),
                          "mean_p_yes": float(p[sel].mean()), "share_present": float(y[sel].mean())})
    return {"n": int(len(p)), "brier": float(np.mean((p - y) ** 2)), "ece": float(ece), "auroc": auroc(p, y),
            "reliability": table}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--measurement-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--verified", default=None)
    args = parser.parse_args(argv)
    measurement_dir, out = Path(args.measurement_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    verified = {(r["erasure"], r["row_id"]) for r in read_jsonl(Path(args.verified))} if args.verified else None
    report: dict = {"verified_only": verified is not None, "models": {}}
    by_model: dict[str, list[pd.DataFrame]] = {}
    audits: dict[str, dict] = {}
    for scores_file in sorted(measurement_dir.glob("*__*/scores.jsonl")):
        model = scores_file.parent.name.split("__")[0]
        by_model.setdefault(model, []).append(pd.DataFrame(read_jsonl(scores_file)))
        manifest = scores_file.parent / "run_manifest.json"
        if manifest.exists():
            audits.setdefault(model, {})[scores_file.parent.name.split("__", 1)[1]] = \
                json.loads(manifest.read_text()).get("generation_score_agreement")
    measurement_report = json.loads((measurement_dir / "report.json").read_text()) if (measurement_dir / "report.json").exists() else {}
    for model, frames in by_model.items():
        s = pd.concat(frames, ignore_index=True)
        if "query_type" not in s:
            s["query_type"] = "target"
        s["query_type"] = s.query_type.fillna("target")
        entry: dict = {"generation_audit_agreement": audits.get(model, {}), "prompts": {}}
        for prompt, g in s.groupby("prompt_id"):
            target = g[g.query_type == "target"]
            present = target[target.view_type.isin(PRESENT)].drop_duplicates(["row_id", "view_type"])
            absent = target[target.view_type.isin(ABSENT)]
            if verified is not None:
                absent = absent[[(e, r) in verified for e, r in zip(absent.erasure, absent.row_id)]]
            hard = g[g.query_type == "hard_absent"]
            p = np.concatenate([present.p_yes.to_numpy(), absent.p_yes.to_numpy(), hard.p_yes.to_numpy()])
            y = np.concatenate([np.ones(len(present)), np.zeros(len(absent)), np.zeros(len(hard))])
            observed = target[target.view_type == "observed"].drop_duplicates("row_id").yes_no_log_odds
            sd = float(observed.std(ddof=1)) if len(observed) > 1 else float("nan")
            effects = {}
            for operator, cells in measurement_report.get("models", {}).get(model, {}).get("per_operator", {}).items():
                cell = cells.get(prompt)
                if cell:
                    effects[operator] = {"artifact_adjusted_effect": cell["artifact_adjusted_effect"],
                                         "standardized": cell["artifact_adjusted_effect"] / sd if sd and sd == sd else None}
            entry["prompts"][prompt] = {**calibration(p, y), "sd_observed_log_odds": sd,
                                        "median_observed_log_odds": float(observed.median()) if len(observed) else None,
                                        "standardized_effects": effects}
        report["models"][model] = entry
    write_json_atomic(out / "summary.json", report)
    print(json.dumps({m: {p: {k: v[k] for k in ("n", "brier", "ece", "auroc")} for p, v in e["prompts"].items()}
                      for m, e in report["models"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
