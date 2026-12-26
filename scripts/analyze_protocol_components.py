#!/usr/bin/env python
r"""What each component of the protocol changes: recognition gate, consensus rule, verification, control.

Usage:
  python scripts/analyze_protocol_components.py --measurement-dir $WORK/measurement --rows-file data/cohorts/coco_verified_286.jsonl \
      --compared-operator photoreal_objectclear --attribution-run box=$WORK/attribution/qwen25vl7b_bbox \
      --attribution-run telea=$WORK/attribution/qwen25vl7b_telea --attribution-run lama=$WORK/attribution/qwen25vl7b_lama \
      --ann-file $COCO_ROOT/annotations/instances_val2017.json --out-dir $WORK/protocol_components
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
from residual_belief.io import read_jsonl, write_json_atomic  # noqa: E402

GATES = {
    "observed_and_crop": lambda w: (w.observed >= 0.5) & (w.target_crop >= 0.5),
    "observed_only": lambda w: w.observed >= 0.5,
    "none": lambda w: pd.Series(True, index=w.index),
}


def share(successes: int, n: int) -> dict:
    return {"count": int(successes), "n": int(n), "rate": (successes / n) if n else float("nan"),
            "wilson95": analysis.wilson_interval(int(successes), int(n))}


def mean_ci(values: pd.Series, rows: pd.Series, n_boot: int, seed: int) -> dict:
    values = values.astype(float)
    ok = values.notna()
    if not ok.any():
        return {"n": 0}
    per_row = values[ok].groupby(rows[ok]).mean()
    rng = np.random.default_rng(seed)
    return {"n": int(len(per_row)), "mean": float(per_row.mean()),
            "ci95": analysis.row_bootstrap_ci(values[ok], rows[ok], n_boot, rng)}


# ------------------------------------------------------------------ measurement

def load_measurement(measurement_dir: Path, strict: set[str]) -> dict[str, pd.DataFrame]:
    by_model: dict[str, list[pd.DataFrame]] = {}
    for scores_file in sorted(measurement_dir.glob("*__*/scores.jsonl")):
        model, operator = scores_file.parent.name.split("__", 1)
        frame = pd.DataFrame(read_jsonl(scores_file))
        if frame.empty:
            continue
        frame["query_type"] = frame.get("query_type", pd.Series("target", index=frame.index)).fillna("target")
        frame["run"] = operator
        audit_file = scores_file.parent / "generation_score_audit.jsonl"
        if audit_file.exists():
            audit = pd.DataFrame(read_jsonl(audit_file))
            if not audit.empty:
                audit = audit[["row_id", "view_id", "prompt_id", "generated_answer"]].drop_duplicates(
                    ["row_id", "view_id", "prompt_id"])
                frame = frame.merge(audit, on=["row_id", "view_id", "prompt_id"], how="left")
        by_model.setdefault(model, []).append(frame[frame.row_id.isin(strict)])
    return {model: pd.concat(frames, ignore_index=True) for model, frames in by_model.items()}


def wide_views(scores: pd.DataFrame, prompt: str, value: str) -> pd.DataFrame:
    target = scores[(scores.query_type == "target") & (scores.prompt_id == prompt)]
    return target.pivot_table(index=["row_id", "erasure"], columns="view_type", values=value, aggfunc="first")


def consensus_rule(k: int) -> int:
    return 2 if k >= 3 else k


def verified_consensus(scores: pd.DataFrame, verified: set, prompt: str = "evidence_strict") -> dict:
    """Consensus persistence (reference rule) on images whose removal is verified under every operator (verification)."""
    p = wide_views(scores, prompt, "p_yes")
    if p.empty:
        return {}
    operators = sorted(p.index.get_level_values("erasure").unique())
    removed = p.target_erased.unstack("erasure")
    recognized = ((p.observed >= 0.5) & (p.target_crop >= 0.5)).unstack("erasure")
    complete = removed.dropna().index.intersection(recognized.dropna().index)
    rows = [r for r in complete if bool(recognized.loc[r].all()) and all((op, r) in verified for op in operators)]
    positives = (removed.loc[rows] >= 0.5).sum(axis=1) if rows else pd.Series(dtype=float)
    required = consensus_rule(len(operators))
    return {"operators": operators, "required": required, "verified_recognized_rows": len(rows),
            **share(int((positives >= required).sum()), len(rows)),
            "per_operator": {op: share(int((removed.loc[rows, op] >= 0.5).sum()), len(rows)) for op in operators}}


def measurement(scores: pd.DataFrame, prompts: list[str], n_boot: int, seed: int) -> dict:
    out: dict = {}
    for prompt in prompts:
        p = wide_views(scores, prompt, "p_yes")
        lo = wide_views(scores, prompt, "yes_no_log_odds")
        if p.empty or not {"observed", "target_crop", "target_erased"} <= set(p.columns):
            continue
        entry: dict = {"gate": {}, "consensus": {}, "adjustment": {}}
        operators = sorted(p.index.get_level_values("erasure").unique())
        for gate_name, gate in GATES.items():
            entry["gate"][gate_name] = {}
            for op in operators:
                w = p.xs(op, level="erasure").dropna(subset=["observed", "target_crop", "target_erased"])
                kept = w[gate(w)]
                entry["gate"][gate_name][op] = share(int((kept.target_erased >= 0.5).sum()), len(kept))
        # Consensus over the rows scored and recognized under every operator.
        removed = p.target_erased.unstack("erasure")
        recognized = ((p.observed >= 0.5) & (p.target_crop >= 0.5)).unstack("erasure")
        complete = removed.dropna().index.intersection(recognized.dropna().index)
        grounded = [r for r in complete if bool(recognized.loc[r].all())]
        positives = (removed.loc[grounded] >= 0.5).sum(axis=1) if grounded else pd.Series(dtype=float)
        k = len(operators)
        rules = {"any": 1, "reference_rule": consensus_rule(k), "strict_majority": k // 2 + 1, "all": k}
        entry["consensus"] = {"operators": operators, "complete_recognized_rows": len(grounded),
                              **{name: {"required": req, **share(int((positives >= req).sum()), len(grounded))}
                                 for name, req in rules.items()}}
        for op in operators:
            w = lo.xs(op, level="erasure")
            g = p.xs(op, level="erasure")
            keep = (g.observed >= 0.5) & (g.target_crop >= 0.5)
            w = w[keep.reindex(w.index).fillna(False)]
            rows = pd.Series(w.index, index=w.index)
            adj = {"raw_deletion_effect": mean_ci(w.observed - w.target_erased, rows, n_boot, seed)}
            if "target_matched_random_edit" in w:
                adj["artifact_adjusted_effect"] = mean_ci(w.target_matched_random_edit - w.target_erased, rows, n_boot, seed)
                adj["matched_edit_drop"] = mean_ci(w.observed - w.target_matched_random_edit, rows, n_boot, seed)
            entry["adjustment"][op] = adj
        # First-token score vs generated answer on the audited target-removed records.
        if "generated_answer" in scores:
            audited = scores[(scores.prompt_id == prompt) & (scores.query_type == "target")
                             & (scores.view_type == "target_erased") & scores.generated_answer.notna()]
            recog = p[(p.observed >= 0.5) & (p.target_crop >= 0.5)].index
            audited = audited[[(r, e) in recog for r, e in zip(audited.row_id, audited.erasure)]]
            entry["scoring_rule"] = {
                "audited_removed_views": int(len(audited)),
                "persistence_first_token": share(int((audited.p_yes >= 0.5).sum()), len(audited)),
                "persistence_generated": share(int((audited.generated_answer == "yes").sum()), len(audited)),
                "agreement": share(int(((audited.p_yes >= 0.5) == (audited.generated_answer == "yes")).sum()), len(audited)),
            }
        absent = scores[(scores.prompt_id == prompt) & (scores.query_type == "hard_absent")
                        & (scores.view_type == "target_erased")]
        if len(absent):
            recog = p[(p.observed >= 0.5) & (p.target_crop >= 0.5)].index
            absent = absent[[(r, e) in recog for r, e in zip(absent.row_id, absent.erasure)]]
            entry["absent_category_on_removed_view"] = {
                op: share(int((g.p_yes >= 0.5).sum()), len(g)) for op, g in absent.groupby("erasure")}
        out[prompt] = entry
    return out


def measurement_failure_cases(scores: pd.DataFrame, operator: str, verified: set | None, k: int) -> list[dict]:
    p = wide_views(scores, "evidence_strict", "p_yes")
    if p.empty or operator not in p.index.get_level_values("erasure"):
        return []
    w = p.xs(operator, level="erasure")
    w = w[(w.observed >= 0.5) & (w.target_crop >= 0.5) & (w.target_erased >= 0.5)]
    if verified is not None:
        w = w[[(operator, r) in verified for r in w.index]]
    w = w.rename_axis("rid").reset_index().sort_values(["target_erased", "rid"], ascending=[False, True]).head(k).set_index("rid")
    paths = scores[(scores.erasure == operator) & (scores.query_type == "target")].drop_duplicates(["row_id", "view_type"])
    paths = paths.set_index(["row_id", "view_type"]).path
    return [{"row_id": r, "p_yes_observed": float(x.observed), "p_yes_removed": float(x.target_erased),
             "observed_path": paths.get((r, "observed")), "removed_path": paths.get((r, "target_erased"))}
            for r, x in w.iterrows()]


# ------------------------------------------------------------------ attribution

def target_boxes(ann_file: Path | None) -> dict[int, list[float]]:
    if ann_file is None:
        return {}
    data = json.loads(Path(ann_file).read_text())
    return {int(a["id"]): a["bbox"] for a in data["annotations"]}


def padded(box: list[float], frac: float = 0.05) -> list[float]:
    x, y, w, h = box
    px, py = round(w * frac), round(h * frac)
    return [x - px, y - py, x + w + px, y + h + py]


def intersects(a: list[float], box: list[float]) -> bool:
    x, y, w, h = box
    return not (x + w <= a[0] or x >= a[2] or y + h <= a[1] or y >= a[3])


def attribution(run: Path, tag: str, boxes: dict, n_boot: int, n_perm: int, seed: int) -> dict:
    scores = pd.DataFrame(read_jsonl(run / f"scores_{tag}.jsonl"))
    scores = scores[scores.prompt_id == "neutral"]
    if scores.empty:
        return {"note": "no neutral-prompt scores"}
    out: dict = {"erasure": sorted(scores.erasure.dropna().unique().tolist()) if "erasure" in scores else None}
    base = scores[scores.view_type == "target_erased"].set_index("row_id").yes_no_log_odds
    removal = scores[scores.view_type == "residual_ablation"].copy()
    removal["raw_effect"] = removal.row_id.map(base) - removal.yes_no_log_odds
    rows = removal.row_id
    rng = np.random.default_rng(seed)
    per_row = removal.groupby("row_id").raw_effect.mean()
    out["control_none"] = {"pairs": int(len(removal)), "images": int(per_row.size),
                           "image_weighted_mean": float(per_row.mean()),
                           "ci95": analysis.row_bootstrap_ci(removal.raw_effect, rows, n_boot, rng)}
    # Overlap with the target's edited box (COCO boxes when given, else touching bounding boxes).
    target_of = scores.drop_duplicates("row_id").set_index("row_id").target_annotation_id.astype(int)
    if boxes:
        def overlaps(row_id: str, residual_id: int) -> bool:
            t = boxes.get(int(target_of[row_id])), boxes.get(int(residual_id))
            return bool(t[0] is not None and t[1] is not None and intersects(padded(t[0]), t[1]))
        rule = "residual COCO box intersects the target's COCO box enlarged by 5% per side"
    else:
        gap = removal.set_index(["row_id", "residual_annotation_id"]).target_bbox_gap_norm
        def overlaps(row_id: str, residual_id: int) -> bool:
            return bool(gap.get((row_id, residual_id), np.nan) == 0)
        rule = "unpadded bounding boxes touch or overlap (target_bbox_gap_norm == 0)"
    out["overlap_rule"] = rule
    for name, view_type in [("geometric", "matched_random_ablation"), ("localstat", "localstat_ablation")]:
        if view_type not in set(scores.view_type):
            continue
        pairs = analysis.specificity_pairs(scores, view_type, "neutral")
        if pairs.empty:
            continue
        pairs["overlaps_target_edit"] = [overlaps(r, int(a)) for r, a in zip(pairs.row_id, pairs.residual_annotation_id)]
        obj_rng = np.random.default_rng(seed)
        entry = {
            "image_weighted": analysis.population_specificity(pairs, n_boot, n_perm, seed),
            "object_weighted": {"pairs": int(len(pairs)), "mean": float(pairs.specificity_log_odds.mean()),
                                "ci95": _object_weighted_ci(pairs, n_boot, obj_rng)},
            "share_overlapping_target_edit": float(pairs.overlaps_target_edit.mean()),
        }
        clean = pairs[~pairs.overlaps_target_edit]
        if clean.row_id.nunique() >= 20:
            entry["excluding_overlap"] = analysis.population_specificity(clean, n_boot, n_perm, seed)
        out[name] = entry
        if name == "localstat":
            ordered = pairs.sort_values(["specificity_log_odds", "row_id", "residual_annotation_id"])
            keep = ["row_id", "residual_annotation_id", "residual_category", "specificity_log_odds",
                    "removal_view_id", "control_view_id"]
            out["failure_cases"] = {"most_negative": ordered.head(8)[keep].to_dict("records"),
                                    "most_positive": ordered.tail(8)[keep].iloc[::-1].to_dict("records")}
    return out


def _object_weighted_ci(pairs: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> list[float]:
    groups = [g.specificity_log_odds.to_numpy() for _, g in pairs.groupby("row_id")]
    boot = np.empty(n_boot)
    for i in range(n_boot):
        chosen = rng.integers(0, len(groups), len(groups))
        boot[i] = np.concatenate([groups[j] for j in chosen]).mean()
    return [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def run_cost(run_dir: Path) -> dict:
    cost = {}
    for manifest in sorted(run_dir.glob("*manifest*.json")):
        data = json.loads(manifest.read_text())
        runtime, rows = data.get("runtime_seconds"), data.get("rows")
        if isinstance(runtime, dict) and rows:
            total = runtime.get("total_current_invocation") or sum(v for v in runtime.values() if isinstance(v, (int, float)))
            cost[manifest.name] = {"rows": rows, "seconds": total, "seconds_per_image": total / rows,
                                   "peak_memory_mib": data.get("cuda_peak_memory_allocated_mib")}
    return cost


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--measurement-dir", default=None)
    parser.add_argument("--rows-file", default=None)
    parser.add_argument("--compared-operator", default="photoreal_objectclear")
    parser.add_argument("--verified", default=None, help="verification verified_removals.jsonl (erasure, row_id)")
    parser.add_argument("--attribution-run", action="append", default=[], help="NAME=DIR[:MODEL_TAG] (tag default qwen25vl7b)")
    parser.add_argument("--ann-file", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--permutations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260813)
    args = parser.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"measurement": {}, "attribution": {}, "cost": {}, "failure_cases": {}}
    if args.measurement_dir and args.rows_file:
        strict = {r["row_id"] for r in read_jsonl(Path(args.rows_file))}
        verified = ({(r["erasure"], r["row_id"]) for r in read_jsonl(Path(args.verified))} if args.verified else None)
        for model, scores in load_measurement(Path(args.measurement_dir), strict).items():
            prompts = sorted(scores.prompt_id.unique())
            report["measurement"][model] = measurement(scores, prompts, args.bootstrap, args.seed)
            if verified is not None:  # consensus persistence on verified removals
                report["measurement"][model]["verified_consensus"] = verified_consensus(scores, verified)
            report["failure_cases"][f"measurement_{model}"] = measurement_failure_cases(scores, args.compared_operator, verified, 8)
        for run_dir in sorted(Path(args.measurement_dir).glob("*__*")):
            report["cost"][run_dir.as_posix()] = run_cost(run_dir)
    boxes = target_boxes(Path(args.ann_file)) if args.ann_file else {}
    for spec in args.attribution_run:
        name, rest = spec.split("=", 1)
        run_dir, _, tag = rest.partition(":")
        result = attribution(Path(run_dir), tag or "qwen25vl7b", boxes, args.bootstrap, args.permutations, args.seed)
        report["failure_cases"][f"attribution_{name}"] = result.pop("failure_cases", None)
        report["attribution"][name] = result
        report["cost"][f"attribution/{name}"] = run_cost(Path(run_dir))
    write_json_atomic(out / "summary.json", report)
    brief = {m: {p: {"gate": {g: {o: round(v["rate"], 3) for o, v in ops.items()} for g, ops in e["gate"].items()},
                     "consensus": {k: v["rate"] for k, v in e["consensus"].items() if isinstance(v, dict)}}
                 for p, e in prompts.items() if "gate" in e} for m, prompts in report["measurement"].items()}
    brief["attribution"] = {n: {c: e[c]["image_weighted"]["image_weighted_mean"] for c in ("geometric", "localstat") if c in e}
                            for n, e in report["attribution"].items()}
    print(json.dumps(brief, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
