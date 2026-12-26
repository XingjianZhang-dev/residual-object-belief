#!/usr/bin/env python
r"""Attribution stage with two controls per surviving object: geometric and statistics-matched.

Usage:
  python scripts/attribute_with_controls.py render --rows-file data/cohorts/coco_2000.jsonl \
      --row-ids data/cohorts/coco_2000_rows.txt --placements data/placements/controls_statistics/placements.jsonl \
      --ann-file $COCO_ROOT/annotations/instances_val2017.json --image-dir $COCO_ROOT/val2017 \
      --out-dir $WORK/attribution/qwen25vl7b_bbox
  python scripts/attribute_with_controls.py score --out-dir $WORK/attribution/qwen25vl7b_bbox \
      --model-id $MODELS_DIR/Qwen2.5-VL-7B-Instruct --prompt neutral --batch-size 4 --local-files-only
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief import cohorts, configs, localstats, quality, stages  # noqa: E402
from residual_belief.configs import PROMPTS  # noqa: E402
from residual_belief.io import append_jsonl, done_keys, read_jsonl, sha256_file, stable_unit, write_json_atomic  # noqa: E402

SCORED_VIEW_TYPES = {
    "observed",
    "target_erased",
    "residual_ablation",
    "matched_random_ablation",
    "localstat_ablation",
}
MAX_RESIDUALS = 12


def load_image(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def render_row(row: dict[str, Any], out_dir: Path, erasure, renderer, placements: dict) -> tuple[list[dict], list[dict], list[str]]:
    """Reference views plus local-statistics controls and CPU quality records."""
    decode = stages.coco_rows().decode_coco_mask
    problems: list[str] = []
    views = renderer.render_counterfactual_row(row, out_dir / "views", erasure, max_residuals=MAX_RESIDUALS)
    meta = {
        "row_id": row["row_id"],
        "image_id": row["image_id"],
        "target_category": row["target_category"],
        "target_annotation_id": row["target_annotation_id"],
        "split": row.get("split"),
        "target_area_frac": row.get("target_area_frac"),
        "object_count": row.get("object_count"),
        "erasure": erasure.mode,
    }
    views = [{**meta, **view} for view in views]
    by_id = {view["view_id"]: view for view in views}

    image = load_image(row["image_path"])
    height, width = image.shape[:2]
    target_mask = decode(row["target_annotation"], height, width)
    target_erased, effective_target = erasure.erase(image, target_mask)
    all_annotation_mask = effective_target.copy()
    for ann in row["residual_annotations"]:
        all_annotation_mask |= erasure.effective_mask(decode(ann, height, width))
    category_by_id = {
        int(ann["id"]): category
        for ann, category in zip(row["residual_annotations"], row["residual_object_classes"])
    }
    row_dir = out_dir / "views" / row["row_id"]
    base_decoded = load_image(by_id["target_erased"]["path"])
    quality_rows: list[dict] = []

    for ann in cohorts.top_residuals(row, MAX_RESIDUALS):
        annotation_id = int(ann["id"])
        residual_mask = decode(ann, height, width)
        residual_effective = erasure.effective_mask(residual_mask)
        random_mask = renderer.matched_random_mask(
            residual_mask, all_annotation_mask, row["row_id"], annotation_id,
            effective_transform=erasure.effective_mask,
        )
        random_effective = erasure.effective_mask(random_mask)
        random_view = by_id[f"matched_random_{annotation_id}"]
        if int(random_effective.sum()) != int(random_view["edited_pixels"]):
            problems.append(f"{row['row_id']}:{annotation_id}: geometric control mismatch")
        edits = [
            (f"residual_{annotation_id}", residual_effective),
            (f"matched_random_{annotation_id}", random_effective),
        ]
        placement = placements.get((row["row_id"], annotation_id))
        if placement is not None and placement.get("valid"):
            placed = localstats.place_silhouette(residual_mask, placement["top"], placement["left"])
            ablated, effective = erasure.erase(target_erased, placed)
            expected = localstats.rect_mask((height, width), tuple(placement["control_rect"]))
            overlap = float(np.logical_and(effective, all_annotation_mask).sum() / max(1, int(effective.sum())))
            if not np.array_equal(effective, expected) or overlap > 0:
                problems.append(f"{row['row_id']}:{annotation_id}: local-statistics control gate failed")
                continue
            path = renderer.save_rgb(ablated, row_dir / f"localstat_{annotation_id}.jpg")
            record = {
                **meta,
                "view_id": f"localstat_{annotation_id}",
                "view_type": "localstat_ablation",
                "path": path,
                "matched_residual_annotation_id": annotation_id,
                "residual_category": category_by_id[annotation_id],
                "edited_pixels": int(effective.sum()),
                "forbidden_overlap_frac": overlap,
                "matched_control_valid": overlap <= 1e-12,
                "standardized_distance": placement["standardized_distance"],
                "n_valid_locations": placement["n_valid"],
                **renderer.relative_geometry(placed, target_mask),
            }
            views.append(record)
            edits.append((record["view_id"], effective))
        for view_id, edit_mask in edits:
            edited = load_image(next(v for v in views if v["view_id"] == view_id)["path"])
            quality_rows.append(
                {"row_id": row["row_id"], "view_id": view_id, "residual_annotation_id": annotation_id,
                 **quality.edit_quality(base_decoded, edited, edit_mask)}
            )
    return views, quality_rows, problems


def cmd_render(args: argparse.Namespace) -> int:
    renderer = stages.object_renderer()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = cohorts.load_rows(Path(args.rows_file), Path(args.ann_file), Path(args.image_dir), None)
    wanted = set(cohorts.read_id_list(Path(args.row_ids))) if args.row_ids else {r["row_id"] for r in rows}
    rows = [row for row in rows if row["row_id"] in wanted]
    placements = {
        (p["row_id"], int(p["residual_annotation_id"])): p for p in read_jsonl(Path(args.placements))
    } if args.placements else {}
    erasure = renderer.ErasureEngine(args.erasure, lama_model_path=args.lama_model)
    if args.erasure != "bbox_mean" and placements:
        print("local-statistics placements are defined for box replacement only; ignored for", args.erasure, flush=True)
        placements = {}
    views_path, quality_path = out_dir / "views.jsonl", out_dir / "quality.jsonl"
    done = {key[0] for key in done_keys(out_dir / "rendered_rows.jsonl", ["row_id"])}
    problems_all: list[str] = []
    started = time.perf_counter()
    for index, row in enumerate(rows, start=1):
        if row["row_id"] in done:
            continue
        views, quality_rows, problems = render_row(row, out_dir, erasure, renderer, placements)
        problems_all.extend(problems)
        append_jsonl(views_path, views)
        append_jsonl(quality_path, quality_rows)
        append_jsonl(out_dir / "rendered_rows.jsonl", [{"row_id": row["row_id"], "problems": problems}])
        if index % 50 == 0:
            print(f"rendered {index}/{len(rows)} rows, {time.perf_counter() - started:.0f}s", flush=True)
    # Gate results of every rendered row, including rows rendered by earlier (resumed) invocations.
    rendered = read_jsonl(out_dir / "rendered_rows.jsonl")
    problems_all = [problem for record in rendered for problem in record.get("problems", [])]
    write_json_atomic(out_dir / "render_manifest.json", {
        "rows": len(rows), "rows_rendered": len({record["row_id"] for record in rendered}),
        "placements_file": args.placements,
        "placements_sha256": sha256_file(Path(args.placements)) if args.placements else None,
        "max_residuals": MAX_RESIDUALS,
        "renderer": "residual_belief/render/object_views.py", "problems": problems_all,
    })
    if problems_all:
        print(f"GATE FAILED for {len(problems_all)} items; see render_manifest.json", flush=True)
        return 2
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    views = [v for v in read_jsonl(out_dir / "views.jsonl") if v["view_type"] in SCORED_VIEW_TYPES]
    prompt_ids = args.prompt or ["neutral"]
    scores_path = out_dir / f"scores_{args.model_tag}.jsonl"
    completed = done_keys(scores_path, ["row_id", "view_id", "prompt_id"])
    tasks = [
        (view, prompt_id, PROMPTS[prompt_id].format(target=view["target_category"]))
        for view in views
        for prompt_id in prompt_ids
        if (str(view["row_id"]), str(view["view_id"]), prompt_id) not in completed
    ]
    max_pixels = None
    if not args.mock and not (args.model_id or args.model_key):
        raise SystemExit("give --model-id or --model-key")
    if args.mock:
        from residual_belief.scoring import MockScorer

        model = MockScorer()
    elif args.model_key:
        from residual_belief.scoring import make_scorer

        model, settings = make_scorer(args.model_key, "attribution", local_files_only=True)
        args.model_id = configs.model_path(args.model_key)
        args.batch_size = settings["batch_size"]
        max_pixels = settings["max_pixels"]
    else:
        model = stages.scorer_module().ScoredHfVLM(
            args.model_id, local_files_only=args.local_files_only, max_pixels=None, gpu_memory_fraction=None
        )
    for start in range(0, len(tasks), args.batch_size):
        batch = tasks[start : start + args.batch_size]
        scored = model.score_batch([t[0]["path"] for t in batch], [t[2] for t in batch])
        append_jsonl(scores_path, [
            {**view, "prompt_id": prompt_id, "prompt": prompt, "model_id": args.model_id, **score}
            for (view, prompt_id, prompt), score in zip(batch, scored)
        ])
    records = read_jsonl(scores_path)
    audit = [r for r in records if stable_unit(f"{r['row_id']}:{r['view_id']}:{r['prompt_id']}") < args.audit_fraction]
    agreements = []
    if audit and not args.mock:
        for start in range(0, len(audit), args.batch_size):
            batch = audit[start : start + args.batch_size]
            texts = model.generate_batch([r["path"] for r in batch], [r["prompt"] for r in batch])
            for record, text in zip(batch, texts):
                lowered = text.strip().lower()
                parsed = "yes" if lowered.startswith("yes") else "no" if lowered.startswith("no") else None
                if parsed is not None:
                    agreements.append(parsed == ("yes" if record["p_yes"] >= 0.5 else "no"))
    write_json_atomic(out_dir / f"score_manifest_{args.model_tag}.json", {
        "model_id": args.model_id, "prompts": prompt_ids, "views_scored": len({(r['row_id'], r['view_id']) for r in records}),
        "score_records": len(records), "generation_audit_records": len(agreements),
        "generation_score_agreement": (sum(agreements) / len(agreements)) if agreements else None,
        "max_pixels": max_pixels, "batch_size": args.batch_size, "mock": bool(args.mock),
    })
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    render = sub.add_parser("render")
    render.add_argument("--rows-file", required=True)
    render.add_argument("--row-ids", default=None)
    render.add_argument("--placements", default=None)
    render.add_argument("--ann-file", required=True)
    render.add_argument("--image-dir", required=True)
    render.add_argument("--out-dir", required=True)
    render.add_argument("--erasure", default="bbox_mean", choices=["bbox_mean", "telea", "lama"],
                        help="reference attribution-stage operator; lama needs --lama-model")
    render.add_argument("--lama-model", default=None)
    score = sub.add_parser("score")
    score.add_argument("--out-dir", required=True)
    score.add_argument("--model-id", default=None)
    score.add_argument("--model-key", default=None, choices=sorted(configs.ATTRIBUTION),
                       help="use residual_belief/configs.py ATTRIBUTION settings and weights path of this model")
    score.add_argument("--model-tag", default="qwen25vl7b")
    score.add_argument("--prompt", action="append", choices=sorted(PROMPTS), default=None)
    score.add_argument("--batch-size", type=int, default=4)
    score.add_argument("--audit-fraction", type=float, default=0.01)
    score.add_argument("--local-files-only", action="store_true")
    score.add_argument("--mock", action="store_true", help="CPU plumbing test with a mock scorer")
    args = parser.parse_args(argv)
    return cmd_render(args) if args.command == "render" else cmd_score(args)


if __name__ == "__main__":
    raise SystemExit(main())
