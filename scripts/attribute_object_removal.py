#!/usr/bin/env python
"""Attribution stage for one model and one removal operator.

On the target-removed image the script removes each surviving annotated object in turn, renders an edit of
the same shape at an object-free location, and scores the target question on every view.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from residual_belief.data.coco_rows import decode_coco_mask
from residual_belief.models.hf_vlm import ScoredHfVLM
from residual_belief.render.object_views import ErasureEngine, render_counterfactual_row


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
    parser.add_argument(
        "--views-file",
        help=(
            "Reuse an existing views.jsonl for cross-model scoring. The file must cover "
            "every requested row and match --erasure; no images are copied or rerendered."
        ),
    )
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--erasure", choices=["bbox_mean", "telea", "lama"], required=True)
    parser.add_argument(
        "--lama-model-path",
        help="Local ModelScope LaMa directory; required when --erasure lama.",
    )
    parser.add_argument("--num-rows", type=int, default=None)
    parser.add_argument("--max-residuals", type=int, default=8)
    parser.add_argument("--include-pairs", action="store_true")
    parser.add_argument("--max-pairs", type=int, default=10)
    parser.add_argument("--prompt", action="append", choices=sorted(PROMPTS), default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--audit-generations",
        type=int,
        default=64,
        help="Also greedily generate this many answers to audit score/label agreement.",
    )
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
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
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(
        Path(args.rows_file), Path(args.ann_file), Path(args.image_dir), args.num_rows
    )
    views_path = Path(args.views_file) if args.views_file else out_dir / "views.jsonl"
    view_rows = read_jsonl(views_path) if views_path.exists() else []
    requested_row_ids = {row["row_id"] for row in rows}
    view_rows = [
        row
        for row in view_rows
        if row["row_id"] in requested_row_ids and row.get("erasure") == args.erasure
    ]
    completed_render_rows = {
        row["row_id"] for row in view_rows if row["view_type"] == "target_erased"
    }
    missing_rows = [row for row in rows if row["row_id"] not in completed_render_rows]
    if args.views_file and missing_rows:
        raise ValueError(
            f"Shared views file lacks {len(missing_rows)} requested {args.erasure} rows: "
            f"{views_path}"
        )
    if missing_rows:
        erasure = ErasureEngine(args.erasure, lama_model_path=args.lama_model_path)
        for render_index, row in enumerate(
            tqdm(missing_rows, desc=f"render-{args.erasure}"), start=1
        ):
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
            if render_index % 25 == 0:
                write_jsonl(views_path, view_rows)
        write_jsonl(views_path, view_rows)
    if args.render_only:
        print(json.dumps({"rows": len(rows), "views": len(view_rows), "render_only": True}))
        return 0

    prompt_ids = args.prompt or ["neutral", "visible_strict", "evidence_strict"]
    output_path = out_dir / "scores.jsonl"
    completed: set[tuple[str, str, str]] = set()
    if output_path.exists():
        for record in read_jsonl(output_path):
            completed.add((record["row_id"], record["view_id"], record["prompt_id"]))
    tasks: list[tuple[dict[str, Any], str, str]] = []
    for view in view_rows:
        for prompt_id in prompt_ids:
            key = (view["row_id"], view["view_id"], prompt_id)
            if key in completed:
                continue
            tasks.append(
                (view, prompt_id, PROMPTS[prompt_id].format(target=view["target_category"]))
            )

    model = ScoredHfVLM(
        args.model_id,
        local_files_only=args.local_files_only,
    )
    for start in tqdm(range(0, len(tasks), args.batch_size), desc="score"):
        batch = tasks[start : start + args.batch_size]
        scored = model.score_batch(
            [item[0]["path"] for item in batch], [item[2] for item in batch]
        )
        audit_count = max(0, min(len(batch), args.audit_generations - start))
        generated = model.generate_batch(
            [item[0]["path"] for item in batch[:audit_count]],
            [item[2] for item in batch[:audit_count]],
        ) if audit_count else []
        records = []
        for batch_index, ((view, prompt_id, prompt), score) in enumerate(zip(batch, scored)):
            audit = {}
            if batch_index < audit_count:
                answer = generated[batch_index]
                normalized = answer.strip().lower()
                generated_binary = (
                    "yes" if normalized.startswith("yes")
                    else "no" if normalized.startswith("no")
                    else "other"
                )
                audit = {
                    "generated_answer": answer,
                    "generated_binary": generated_binary,
                    "score_binary": "yes" if score["p_yes"] >= 0.5 else "no",
                }
            records.append(
                {
                    **view,
                    "prompt_id": prompt_id,
                    "prompt": prompt,
                    "model_id": args.model_id,
                    **score,
                    **audit,
                }
            )
        append_jsonl(output_path, records)
    all_scores = read_jsonl(output_path)
    audited = [row for row in all_scores if "generated_binary" in row]
    valid_audited = [row for row in audited if row["generated_binary"] in {"yes", "no"}]
    manifest = {
        "model_id": args.model_id,
        "erasure": args.erasure,
        "rows": len(rows),
        "views": len(view_rows),
        "prompts": prompt_ids,
        "score_records": len(all_scores),
        "generation_audit_records": len(audited),
        "generation_audit_parse_rate": (
            len(valid_audited) / len(audited) if audited else None
        ),
        "generation_score_agreement": (
            sum(row["generated_binary"] == row["score_binary"] for row in valid_audited)
            / len(valid_audited)
            if valid_audited
            else None
        ),
        "max_residuals": args.max_residuals,
        "include_pairs": args.include_pairs,
        "views_file": str(views_path),
        "views_reused_without_rerendering": bool(args.views_file),
        "selection_outcome_blind": all(
            bool(row.get("selection_outcome_blind")) for row in rows
        ),
        "model_device_map": getattr(model, "device_map", None),
        "gpu_only_no_cpu_disk_offload": not any(
            str(mapped_device).lower() in {"cpu", "disk", "meta"}
            for mapped_device in (getattr(model, "device_map", None) or {}).values()
        ),
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
