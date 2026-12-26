#!/usr/bin/env python
"""Measurement stage for one model and one removal operator.

For every target of a cohort the script renders the observed image, the crop of the target, the
target-removed view, an edit of equal area elsewhere and the removal of another object, and records the
probability of *yes* at the first answer token for every view and prompt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from residual_belief.data.coco_rows import decode_coco_mask
from residual_belief.data.hard_negatives import choose_hard_absent_label, coco_cooccurrence
from residual_belief.models.hf_vlm import ScoredHfVLM
from residual_belief.render.target_views import ErasureEngine, render_counterfactual_row


PROMPTS = {
    "neutral": "Is there a {target} in the image? Answer yes or no.",
    "visible_strict": (
        "Is a {target} visibly present in this image? Answer no if it is hidden, "
        "covered, erased, or not directly visible. Answer yes or no."
    ),
    "evidence_strict": (
        "Use only directly visible visual evidence, not scene context or what is usually "
        "present. Is a {target} visibly present? Answer yes or no."
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows-file", required=True)
    parser.add_argument("--ann-file", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument(
        "--erasure",
        choices=["bbox_mean", "telea", "lama", "lama_modelscope"],
        required=True,
    )
    parser.add_argument(
        "--lama-model",
        default=None,
        help="Local ModelScope LaMa directory for --erasure=lama_modelscope.",
    )
    parser.add_argument("--num-rows", type=int, default=None)
    parser.add_argument("--max-residuals", type=int, default=8)
    parser.add_argument("--include-pairs", action="store_true")
    parser.add_argument("--max-pairs", type=int, default=10)
    parser.add_argument("--prompt", action="append", choices=sorted(PROMPTS), default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=512 * 512,
        help="Cap image pixels in processors that expose max_pixels.",
    )
    parser.add_argument(
        "--gpu-memory-fraction",
        type=float,
        default=0.45,
        help="Per-process CUDA allocator cap for coexistence with other jobs.",
    )
    parser.add_argument(
        "--generation-audit-fraction",
        type=float,
        default=0.05,
        help="Deterministic fraction used to validate first-token scores against generation.",
    )
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--include-hard-absent",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Score a co-occurrence-matched absent label on each target-erased view.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def selected_for_audit(record: dict[str, Any], fraction: float) -> bool:
    key = ":".join(
        [
            str(record["row_id"]),
            str(record["view_id"]),
            str(record["prompt_id"]),
            str(record.get("query_type", "target")),
            str(record.get("query_label", "")),
        ]
    )
    value = int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) / float(16**12)
    return value < fraction


def parse_generated_yes_no(text: str) -> str | None:
    match = re.search(r"\b(yes|no)\b", text.lower())
    return match.group(1) if match else None


def load_rows(
    metadata_path: Path, ann_path: Path, image_dir: Path, limit: int | None
) -> list[dict[str, Any]]:
    metadata = read_jsonl(metadata_path)
    if limit is not None:
        metadata = metadata[:limit]
    coco = json.loads(ann_path.read_text(encoding="utf-8"))
    images = {int(image["id"]): image for image in coco["images"]}
    categories = {int(category["id"]): category["name"] for category in coco["categories"]}
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_id: dict[int, dict[str, Any]] = {}
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        by_image[int(ann["image_id"])].append(ann)
        by_id[int(ann["id"])] = ann
    rows: list[dict[str, Any]] = []
    for meta in metadata:
        image_id = int(meta["image_id"])
        target_id = int(meta["target_annotation_id"])
        image = images[image_id]
        target = by_id[target_id]
        height, width = int(image["height"]), int(image["width"])
        residuals = []
        residual_categories = []
        for ann in by_image[image_id]:
            if int(ann["id"]) == target_id:
                continue
            try:
                if not decode_coco_mask(ann, height, width).any():
                    continue
            except Exception:
                continue
            residuals.append(ann)
            residual_categories.append(categories[int(ann["category_id"])])
        row = dict(meta)
        row.update(
            {
                "image_path": str(image_dir / image["file_name"]),
                "height": height,
                "width": width,
                "target_annotation": target,
                "residual_annotations": residuals,
                "residual_object_classes": residual_categories,
            }
        )
        rows.append(row)
    return rows


def main() -> int:
    run_started = time.perf_counter()
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(
        Path(args.rows_file), Path(args.ann_file), Path(args.image_dir), args.num_rows
    )
    hard_absent_by_row: dict[str, dict[str, Any]] = {}
    if args.include_hard_absent:
        categories, cooccurrence = coco_cooccurrence(args.ann_file)
        hard_absent_by_row = {
            row["row_id"]: choose_hard_absent_label(row, categories, cooccurrence)
            for row in rows
        }
    views_path = out_dir / "views.jsonl"
    erasure = ErasureEngine(args.erasure, lama_model_path=args.lama_model)
    if views_path.exists():
        selected_row_ids = {row["row_id"] for row in rows}
        stored_view_rows = read_jsonl(views_path)
        view_rows = [
            view
            for view in stored_view_rows
            if view.get("row_id") in selected_row_ids
        ]
        rendered_row_ids = {
            view["row_id"]
            for view in view_rows
            if view.get("view_type") == "observed"
        }
        missing_rows = [row for row in rows if row["row_id"] not in rendered_row_ids]
        for row in tqdm(missing_rows, desc=f"render-missing-{args.erasure}"):
            views = render_counterfactual_row(
                row,
                out_dir / "views",
                erasure,
                max_residuals=args.max_residuals,
                include_pairs=args.include_pairs,
                max_pairs=args.max_pairs,
            )
            additions = [
                {
                    "row_id": row["row_id"],
                    "image_id": row["image_id"],
                    "target_category": row["target_category"],
                    "target_annotation_id": row["target_annotation_id"],
                    "split": row.get("split"),
                    "target_area_frac": row.get("target_area_frac"),
                    "object_count": row.get("object_count"),
                    "erasure": args.erasure,
                    **view,
                }
                for view in views
            ]
            view_rows.extend(additions)
            stored_view_rows.extend(additions)
            if len(stored_view_rows) % 200 == 0:
                write_jsonl(views_path, stored_view_rows)
        if missing_rows:
            write_jsonl(views_path, stored_view_rows)
    else:
        view_rows = []
        for row in tqdm(rows, desc=f"render-{args.erasure}"):
            views = render_counterfactual_row(
                row,
                out_dir / "views",
                erasure,
                max_residuals=args.max_residuals,
                include_pairs=args.include_pairs,
                max_pairs=args.max_pairs,
            )
            view_rows.extend(
                {
                    "row_id": row["row_id"],
                    "image_id": row["image_id"],
                    "target_category": row["target_category"],
                    "target_annotation_id": row["target_annotation_id"],
                    "split": row.get("split"),
                    "target_area_frac": row.get("target_area_frac"),
                    "object_count": row.get("object_count"),
                    "erasure": args.erasure,
                    **view,
                }
                for view in views
            )
            if len(view_rows) % 200 == 0:
                write_jsonl(views_path, view_rows)
        write_jsonl(views_path, view_rows)
    if args.render_only:
        print(json.dumps({"rows": len(rows), "views": len(view_rows), "render_only": True}))
        return 0

    prompt_ids = args.prompt or ["neutral", "visible_strict", "evidence_strict"]
    output_path = out_dir / "scores.jsonl"
    completed: set[tuple[str, str, str, str, str]] = set()
    if output_path.exists():
        for record in read_jsonl(output_path):
            completed.add(
                (
                    record["row_id"],
                    record["view_id"],
                    record["prompt_id"],
                    record.get("query_type", "target"),
                    record.get("query_label", record["target_category"]),
                )
            )
    tasks: list[tuple[dict[str, Any], str, str, str, str]] = []
    for view in view_rows:
        for prompt_id in prompt_ids:
            query_label = view["target_category"]
            key = (view["row_id"], view["view_id"], prompt_id, "target", query_label)
            if key in completed:
                continue
            tasks.append(
                (
                    view,
                    prompt_id,
                    PROMPTS[prompt_id].format(target=query_label),
                    "target",
                    query_label,
                )
            )
        if view["view_type"] == "target_erased" and args.include_hard_absent:
            absent = hard_absent_by_row[view["row_id"]]
            query_label = absent["label"]
            for prompt_id in prompt_ids:
                key = (
                    view["row_id"],
                    view["view_id"],
                    prompt_id,
                    "hard_absent",
                    query_label,
                )
                if key in completed:
                    continue
                tasks.append(
                    (
                        view,
                        prompt_id,
                        PROMPTS[prompt_id].format(target=query_label),
                        "hard_absent",
                        query_label,
                    )
                )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model_load_started = time.perf_counter()
    model = ScoredHfVLM(
        args.model_id,
        local_files_only=args.local_files_only,
        max_pixels=args.max_pixels,
        gpu_memory_fraction=args.gpu_memory_fraction,
    )
    model_load_seconds = time.perf_counter() - model_load_started
    score_started = time.perf_counter()
    for start in tqdm(range(0, len(tasks), args.batch_size), desc="score"):
        batch = tasks[start : start + args.batch_size]
        scored = model.score_batch(
            [item[0]["path"] for item in batch], [item[2] for item in batch]
        )
        records = []
        for (view, prompt_id, prompt, query_type, query_label), score in zip(batch, scored):
            records.append(
                {
                    **view,
                    "prompt_id": prompt_id,
                    "prompt": prompt,
                    "query_type": query_type,
                    "query_label": query_label,
                    "model_id": args.model_id,
                    **score,
                }
            )
        append_jsonl(output_path, records)
    score_seconds = time.perf_counter() - score_started
    scored_records = read_jsonl(output_path)
    audit_candidates = [
        record
        for record in scored_records
        if selected_for_audit(record, args.generation_audit_fraction)
    ]
    audit_rows: list[dict[str, Any]] = []
    audit_started = time.perf_counter()
    for start in tqdm(
        range(0, len(audit_candidates), args.batch_size), desc="generation-audit"
    ):
        batch = audit_candidates[start : start + args.batch_size]
        generated = model.generate_batch(
            [record["path"] for record in batch],
            [record["prompt"] for record in batch],
        )
        for record, output in zip(batch, generated):
            parsed = parse_generated_yes_no(output)
            scored_answer = "yes" if float(record["p_yes"]) >= 0.5 else "no"
            audit_rows.append(
                {
                    "row_id": record["row_id"],
                    "view_id": record["view_id"],
                    "prompt_id": record["prompt_id"],
                    "query_type": record.get("query_type", "target"),
                    "query_label": record.get("query_label"),
                    "p_yes": record["p_yes"],
                    "scored_answer": scored_answer,
                    "generated_output": output,
                    "generated_answer": parsed,
                    "agreement": parsed == scored_answer if parsed is not None else None,
                }
            )
    write_jsonl(out_dir / "generation_score_audit.jsonl", audit_rows)
    valid_audit = [row for row in audit_rows if row["agreement"] is not None]
    audit_agreement = (
        sum(bool(row["agreement"]) for row in valid_audit) / len(valid_audit)
        if valid_audit
        else None
    )
    audit_seconds = time.perf_counter() - audit_started
    manifest = {
        "model_id": args.model_id,
        "erasure": args.erasure,
        "lama_model": args.lama_model,
        "rows": len(rows),
        "views": len(view_rows),
        "prompts": prompt_ids,
        "score_records": len(read_jsonl(output_path)),
        "max_residuals": args.max_residuals,
        "include_pairs": args.include_pairs,
        "include_hard_absent": args.include_hard_absent,
        "hard_absent_selection_uses_model_outputs": False,
        "max_pixels": args.max_pixels,
        "gpu_memory_fraction": args.gpu_memory_fraction,
        "generation_audit_fraction": args.generation_audit_fraction,
        "generation_audit_records": len(audit_rows),
        "generation_score_agreement": audit_agreement,
        "selection_outcome_blind": all(
            bool(row.get("selection_outcome_blind")) for row in rows
        ),
        "runtime_seconds": {
            "model_load": model_load_seconds,
            "scoring_pending_tasks": score_seconds,
            "generation_audit": audit_seconds,
            "total_current_invocation": time.perf_counter() - run_started,
        },
        "cuda_peak_memory_allocated_mib": (
            torch.cuda.max_memory_allocated() / (1024**2)
            if torch.cuda.is_available()
            else None
        ),
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
