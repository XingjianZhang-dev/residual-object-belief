#!/usr/bin/env python
r"""Adjacency-matched controls for surviving objects whose box meets the target's.

Place the controls, render the views, score them and analyze the contrast.

Usage:
  python scripts/attribute_adjacent_controls.py place --rows-file data/cohorts/coco_2000.jsonl \
      --ann-file $ANN --image-dir $IMG --out-dir data/placements/controls_adjacent
  python scripts/attribute_adjacent_controls.py render --rows-file ... --placements data/placements/controls_adjacent/placements.jsonl \
      --ann-file $ANN --image-dir $IMG --out-dir $WORK/adjacent/bbox
  python scripts/attribute_adjacent_controls.py score --out-dir $WORK/adjacent/bbox --model-key qwen25vl7b --prompt neutral --prompt evidence_strict
  python scripts/attribute_adjacent_controls.py analyze --out-dir $WORK/adjacent/bbox
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief import cohorts, configs, localstats, stages  # noqa: E402
from residual_belief.configs import PROMPTS  # noqa: E402
from residual_belief.io import append_jsonl, done_keys, read_jsonl, sha256_file, stable_unit, write_json_atomic, write_jsonl_atomic  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MAX_RESIDUALS = 12
SEED = 20261225
MODELS = ["qwen25vl7b", "llava_ov7b", "internvl35_8b", "qwen3vl32b"]


def load_image(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def eligible_objects(row: dict[str, Any], decode, target_mask: np.ndarray) -> list[tuple[dict, np.ndarray, float]]:
    height, width = int(row["height"]), int(row["width"])
    out = []
    for ann in cohorts.top_residuals(row, MAX_RESIDUALS):
        mask = decode(ann, height, width)
        gap = localstats.tight_box_gap(mask, target_mask)
        if gap == 0:
            out.append((ann, mask, gap))
    return out


def cmd_place(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    decode = stages.coco_rows().decode_coco_mask
    rows = cohorts.load_rows(Path(args.rows_file), Path(args.ann_file), Path(args.image_dir), None)
    if args.limit:
        rows = rows[: args.limit]
    scales_manifest = json.loads((ROOT / "data" / "placements" / "controls_statistics" / "placements_manifest.json").read_text())
    scales = scales_manifest["feature_scales"]
    records = []
    for index, row in enumerate(rows, start=1):
        image = load_image(row["image_path"])
        height, width = image.shape[:2]
        if (height, width) != (int(row["height"]), int(row["width"])):
            raise ValueError(f"{row['row_id']}: image size differs from annotation")
        target_mask = decode(row["target_annotation"], height, width)
        objects = eligible_objects(row, decode, target_mask)
        if not objects:
            continue
        target_rect = localstats.effective_rect(target_mask)
        maps = localstats.feature_maps(localstats.box_replace(image, target_rect))
        forbidden = localstats.residual_forbidden_mask(row, decode)
        for ann, mask, _gap in objects:
            choice = localstats.choose_adjacent_control(
                maps, forbidden, mask, target_rect, scales, row["row_id"], int(ann["id"]), tolerance=args.tolerance)
            records.append({"row_id": row["row_id"], "residual_annotation_id": int(ann["id"]), **choice})
        if index % 200 == 0:
            print(f"placed {index}/{len(rows)} rows, {time.perf_counter() - started:.0f}s", flush=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "placements.jsonl" if args.tag is None else f"placements_{args.tag}.jsonl"
    write_jsonl_atomic(out_dir / name, records)
    valid = [r for r in records if r.get("valid")]
    manifest = {
        "purpose": "adjacency-matched controls; computed before any model output.",
        "rows": len(rows), "rows_with_eligible_object": len({r["row_id"] for r in records}),
        "eligible_objects": len(records), "valid_placements": len(valid),
        "rows_with_valid_placement": len({r["row_id"] for r in valid}),
        "invalid_reasons": {reason: sum(1 for r in records if r.get("reason") == reason)
                            for reason in sorted({r.get("reason") for r in records if not r.get("valid")})},
        "tolerance": args.tolerance,
        "median_standardized_distance": float(np.median([r["standardized_distance"] for r in valid])) if valid else None,
        "median_relative_area_difference": float(np.median([abs(r["control_area"] - r["source_area"]) / r["source_area"] for r in valid])) if valid else None,
        "median_relative_overlap_difference": float(np.median([abs(r["control_target_overlap"] - r["source_target_overlap"]) / r["source_area"] for r in valid])) if valid else None,
        "feature_scales_from": "data/placements/controls_statistics/placements_manifest.json",
        "inputs_sha256": {"rows_file": sha256_file(args.rows_file), "ann_file": sha256_file(args.ann_file)},
        "code_sha256": {p.name: sha256_file(p) for p in [Path(localstats.__file__), Path(__file__), Path(cohorts.__file__)]},
        "python": platform.python_version(), "numpy": np.__version__,
        "seconds": round(time.perf_counter() - started, 1),
        "placements_sha256": sha256_file(out_dir / name),
    }
    write_json_atomic(out_dir / name.replace(".jsonl", "_manifest.json"), manifest)
    print(json.dumps({k: manifest[k] for k in ["rows", "rows_with_eligible_object", "eligible_objects", "valid_placements",
                                               "rows_with_valid_placement", "invalid_reasons", "seconds"]}))
    return 0


def render_row(row: dict[str, Any], out_dir: Path, erasure, renderer, placements: dict) -> tuple[list[dict], list[str]]:
    decode = stages.coco_rows().decode_coco_mask
    problems: list[str] = []
    views = renderer.render_counterfactual_row(row, out_dir / "views", erasure, max_residuals=MAX_RESIDUALS)
    meta = {
        "row_id": row["row_id"], "image_id": row["image_id"], "target_category": row["target_category"],
        "target_annotation_id": row["target_annotation_id"], "split": row.get("split"),
        "target_area_frac": row.get("target_area_frac"), "object_count": row.get("object_count"), "erasure": erasure.mode,
    }
    views = [{**meta, **view} for view in views]
    image = load_image(row["image_path"])
    height, width = image.shape[:2]
    target_mask = decode(row["target_annotation"], height, width)
    target_erased, effective_target = erasure.erase(image, target_mask)
    residual_union = np.zeros((height, width), dtype=bool)
    for ann in row["residual_annotations"]:
        residual_union |= erasure.effective_mask(decode(ann, height, width))
    category_by_id = {int(ann["id"]): category for ann, category in zip(row["residual_annotations"], row["residual_object_classes"])}
    eligible = {int(ann["id"]): mask for ann, mask, _gap in eligible_objects(row, decode, target_mask)}
    row_dir = out_dir / "views" / row["row_id"]
    for view in views:
        annotation_id = view.get("residual_annotation_id", view.get("matched_residual_annotation_id"))
        view["scored"] = view["view_type"] in {"observed", "target_erased"} or (
            view["view_type"] in {"residual_ablation", "matched_random_ablation"} and annotation_id is not None and int(annotation_id) in eligible)
    for annotation_id, residual_mask in eligible.items():
        placement = placements.get((row["row_id"], annotation_id))
        if placement is None or not placement.get("valid"):
            continue
        placed = localstats.place_silhouette(residual_mask, placement["top"], placement["left"])
        ablated, effective = erasure.erase(target_erased, placed)
        expected = localstats.rect_mask((height, width), tuple(placement["control_rect"]))
        residual_overlap = int(np.logical_and(effective, residual_union).sum())
        target_overlap = int(np.logical_and(effective, effective_target).sum())
        if (not np.array_equal(effective, expected) or residual_overlap != 0
                or target_overlap != int(round(placement["control_target_overlap"]))):
            problems.append(f"{row['row_id']}:{annotation_id}: adjacent control gate failed "
                            f"(equal={bool(np.array_equal(effective, expected))}, residual_overlap={residual_overlap}, "
                            f"target_overlap={target_overlap} vs {placement['control_target_overlap']})")
            continue
        path = renderer.save_rgb(ablated, row_dir / f"adjacent_{annotation_id}.jpg")
        views.append({
            **meta, "view_id": f"adjacent_{annotation_id}", "view_type": "adjacent_ablation", "path": path,
            "matched_residual_annotation_id": annotation_id, "residual_category": category_by_id[annotation_id],
            "edited_pixels": int(effective.sum()), "forbidden_overlap_frac": 0.0, "matched_control_valid": True,
            "target_overlap_pixels": target_overlap, "source_target_overlap_pixels": int(round(placement["source_target_overlap"])),
            "standardized_distance": placement["standardized_distance"], "n_valid_locations": placement["n_valid"],
            "scored": True, **renderer.relative_geometry(placed, target_mask),
        })
    return views, problems


def cmd_render(args: argparse.Namespace) -> int:
    renderer = stages.object_renderer()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    placements = {(p["row_id"], int(p["residual_annotation_id"])): p for p in read_jsonl(Path(args.placements))}
    wanted = {row_id for row_id, _ in placements}          # rows with at least one eligible object
    rows = [r for r in cohorts.load_rows(Path(args.rows_file), Path(args.ann_file), Path(args.image_dir), None) if r["row_id"] in wanted]
    if args.limit:
        rows = rows[: args.limit]
    erasure = renderer.ErasureEngine("bbox_mean")
    done = {key[0] for key in done_keys(out_dir / "rendered_rows.jsonl", ["row_id"])}
    started = time.perf_counter()
    for index, row in enumerate(rows, start=1):
        if row["row_id"] in done:
            continue
        views, problems = render_row(row, out_dir, erasure, renderer, placements)
        append_jsonl(out_dir / "views.jsonl", views)
        append_jsonl(out_dir / "rendered_rows.jsonl", [{"row_id": row["row_id"], "problems": problems}])
        if index % 100 == 0:
            print(f"rendered {index}/{len(rows)} rows, {time.perf_counter() - started:.0f}s", flush=True)
    rendered = read_jsonl(out_dir / "rendered_rows.jsonl")
    problems_all = [problem for record in rendered for problem in record.get("problems", [])]
    views = read_jsonl(out_dir / "views.jsonl")
    write_json_atomic(out_dir / "render_manifest.json", {
        "rows": len(rows), "rows_rendered": len({r["row_id"] for r in rendered}),
        "placements_file": args.placements, "placements_sha256": sha256_file(Path(args.placements)),
        "views": len(views), "views_scored": sum(1 for v in views if v.get("scored")),
        "adjacent_views": sum(1 for v in views if v["view_type"] == "adjacent_ablation"),
        "renderer": "residual_belief/render/object_views.py", "problems": problems_all,
    })
    print(json.dumps({"rows_rendered": len({r['row_id'] for r in rendered}), "adjacent_views": sum(1 for v in views if v["view_type"] == "adjacent_ablation"),
                      "views_scored": sum(1 for v in views if v.get("scored")), "problems": len(problems_all)}))
    if problems_all:
        print(f"GATE FAILED for {len(problems_all)} items; see render_manifest.json", flush=True)
        return 2
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    manifest = json.loads((out_dir / "render_manifest.json").read_text())
    if manifest.get("problems"):
        raise SystemExit("render gate failed; no score is written")
    views = [v for v in read_jsonl(out_dir / "views.jsonl") if v.get("scored")]
    if args.row_ids:
        wanted = set(cohorts.read_id_list(Path(args.row_ids)))
        views = [v for v in views if v["row_id"] in wanted]
    prompt_ids = args.prompt or ["neutral"]
    scores_path = out_dir / f"scores_{args.model_key}.jsonl"
    completed = done_keys(scores_path, ["row_id", "view_id", "prompt_id"])
    tasks = [(view, prompt_id, PROMPTS[prompt_id].format(target=view["target_category"]))
             for view in views for prompt_id in prompt_ids
             if (str(view["row_id"]), str(view["view_id"]), prompt_id) not in completed]
    if args.mock:
        from residual_belief.scoring import MockScorer

        model, batch_size, max_pixels = MockScorer(), 4, None
    else:
        from residual_belief.scoring import make_scorer

        model, settings = make_scorer(args.model_key, "attribution", local_files_only=True)
        batch_size, max_pixels = settings["batch_size"], settings["max_pixels"]
    started = time.perf_counter()
    for start in range(0, len(tasks), batch_size):
        batch = tasks[start : start + batch_size]
        scored = model.score_batch([t[0]["path"] for t in batch], [t[2] for t in batch])
        append_jsonl(scores_path, [{**view, "prompt_id": prompt_id, "prompt": prompt, "model_key": args.model_key, **score}
                                   for (view, prompt_id, prompt), score in zip(batch, scored)])
        if (start // batch_size) % 250 == 0:
            print(f"scored {start + len(batch)}/{len(tasks)} tasks, {time.perf_counter() - started:.0f}s", flush=True)
    records = read_jsonl(scores_path)
    audit = [r for r in records if stable_unit(f"{r['row_id']}:{r['view_id']}:{r['prompt_id']}") < args.audit_fraction]
    agreements = []
    if audit and not args.mock:
        for start in range(0, len(audit), batch_size):
            batch = audit[start : start + batch_size]
            texts = model.generate_batch([r["path"] for r in batch], [r["prompt"] for r in batch])
            for record, text in zip(batch, texts):
                lowered = text.strip().lower()
                parsed = "yes" if lowered.startswith("yes") else "no" if lowered.startswith("no") else None
                if parsed is not None:
                    agreements.append(parsed == ("yes" if record["p_yes"] >= 0.5 else "no"))
    write_json_atomic(out_dir / f"score_manifest_{args.model_key}.json", {
        "model_key": args.model_key, "model_path": None if args.mock else configs.model_path(args.model_key),
        "prompts": prompt_ids, "tasks_expected": len(views) * len(prompt_ids), "score_records": len(records),
        "complete": len(done_keys(scores_path, ["row_id", "view_id", "prompt_id"])) >= len(views) * len(prompt_ids),
        "generation_audit_records": len(agreements),
        "generation_score_agreement": (sum(agreements) / len(agreements)) if agreements else None,
        "max_pixels": max_pixels, "batch_size": batch_size, "mock": bool(args.mock),
        "oom_splits": getattr(model, "oom_splits", 0), "seconds": round(time.perf_counter() - started, 1),
    })
    return 0


def _estimate(pairs, value: str, n_boot: int, seed: int) -> dict[str, Any] | None:
    import pandas as pd  # noqa: F401

    frame = pairs.dropna(subset=[value])
    if frame.row_id.nunique() < 5:
        return None
    per_row = frame.groupby("row_id")[value].mean().to_numpy()
    rng = np.random.default_rng(seed)
    boot = per_row[rng.integers(0, len(per_row), size=(n_boot, len(per_row)))].mean(axis=1)
    return {"mean": float(per_row.mean()), "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "images": int(len(per_row)), "objects": int(len(frame))}


def cmd_analyze(args: argparse.Namespace) -> int:
    import pandas as pd

    from residual_belief import analysis

    out_dir = Path(args.out_dir)
    subset500 = set(cohorts.read_id_list(ROOT / "data" / "cohorts" / "coco_2000_subset_500.txt"))
    report: dict[str, Any] = {"seed": SEED, "bootstrap": args.bootstrap, "models": {}}
    seed = SEED
    for model in MODELS:
        path = out_dir / f"scores_{model}.jsonl"
        manifest_path = out_dir / f"score_manifest_{model}.json"
        if not path.exists() or not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text())
        scores = pd.DataFrame(read_jsonl(path)).drop_duplicates(["row_id", "view_id", "prompt_id"], keep="last")
        entry: dict[str, Any] = {"complete": bool(manifest.get("complete")), "generation_score_agreement": manifest.get("generation_score_agreement"), "prompts": {}}
        for prompt in sorted(scores.prompt_id.unique()):
            far = analysis.specificity_pairs(scores, "matched_random_ablation", prompt)
            adj = analysis.specificity_pairs(scores, "adjacent_ablation", prompt)
            keys = ["row_id", "residual_annotation_id"]
            both = far[keys + ["specificity_log_odds", "primary_eligible"]].rename(columns={"specificity_log_odds": "s_far"}).merge(
                adj[keys + ["specificity_log_odds"]].rename(columns={"specificity_log_odds": "s_adj"}), on=keys, how="inner")
            both["s_far_minus_adj"] = both.s_far - both.s_adj
            adj = adj.rename(columns={"specificity_log_odds": "s_adj"})
            far = far.rename(columns={"specificity_log_odds": "s_far"})
            block: dict[str, Any] = {}
            for name, frame, value in [
                ("far_all_objects|all_images", far, "s_far"), ("far_all_objects|persisting", far[far.primary_eligible], "s_far"),
                ("far_subset500|all_images", far[far.row_id.isin(subset500)], "s_far"),
                ("adjacent|all_images", adj, "s_adj"), ("adjacent|persisting", adj[adj.primary_eligible], "s_adj"),
                ("adjacent|not_persisting", adj[~adj.primary_eligible], "s_adj"),
                ("far_same_objects|all_images", both, "s_far"), ("far_same_objects|persisting", both[both.primary_eligible], "s_far"),
                ("far_minus_adjacent|all_images", both, "s_far_minus_adj"), ("far_minus_adjacent|persisting", both[both.primary_eligible], "s_far_minus_adj"),
            ]:
                seed += 1
                block[name] = _estimate(frame, value, args.bootstrap, seed)
            block["images_persisting_with_adjacent"] = int(adj[adj.primary_eligible].row_id.nunique())
            block["objects_with_adjacent"] = int(len(adj))
            entry["prompts"][prompt] = block
        report["models"][model] = entry
    write_json_atomic(out_dir / "report.json", report)
    print(json.dumps(report, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    place = sub.add_parser("place")
    render = sub.add_parser("render")
    for p in [place, render]:
        p.add_argument("--rows-file", required=True)
        p.add_argument("--ann-file", required=True)
        p.add_argument("--image-dir", required=True)
        p.add_argument("--out-dir", required=True)
        p.add_argument("--limit", type=int, default=None)
    place.add_argument("--tolerance", type=float, default=0.05)
    place.add_argument("--tag", default=None)
    render.add_argument("--placements", required=True)
    score = sub.add_parser("score")
    score.add_argument("--out-dir", required=True)
    score.add_argument("--model-key", required=True, choices=sorted(configs.ATTRIBUTION))
    score.add_argument("--prompt", action="append", choices=sorted(PROMPTS), default=None)
    score.add_argument("--row-ids", default=None)
    score.add_argument("--audit-fraction", type=float, default=0.01)
    score.add_argument("--mock", action="store_true")
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--out-dir", required=True)
    analyze.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args(argv)
    return {"place": cmd_place, "render": cmd_render, "score": cmd_score, "analyze": cmd_analyze}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
