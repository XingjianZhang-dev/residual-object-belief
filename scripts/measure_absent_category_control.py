#!/usr/bin/env python3
"""Control query on the target-removed views: a plausible category that is absent from the image.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from residual_belief.models.hf_vlm import InternVLVLM, LocalHfVLM
from residual_belief.parse.answers import parse_yes_no
from residual_belief.prompts.templates import yes_no_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a co-occurrence-matched absent-label control.")
    parser.add_argument("--base-output", required=True)
    parser.add_argument("--ann-file", required=True)
    parser.add_argument("--model", default="qwen2vl", choices=["qwen2vl", "internvl", "auto"])
    parser.add_argument("--model-id", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-rows", type=int, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_coco_category_sets(ann_file: Path) -> tuple[list[str], dict[str, Counter[str]]]:
    coco = json.loads(ann_file.read_text(encoding="utf-8"))
    cat_by_id = {c["id"]: c["name"] for c in coco.get("categories", [])}
    cats = [c["name"] for c in sorted(coco.get("categories", []), key=lambda c: c["id"])]
    by_image: dict[int, set[str]] = defaultdict(set)
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        name = cat_by_id.get(ann.get("category_id"))
        if name:
            by_image[int(ann["image_id"])].add(name)

    cooc: dict[str, Counter[str]] = {cat: Counter() for cat in cats}
    for cat_set in by_image.values():
        for a in cat_set:
            for b in cat_set:
                if a != b:
                    cooc[a][b] += 1
    return cats, cooc


def stable_jitter(row_id: str, label: str) -> float:
    digest = hashlib.sha1(f"{row_id}:{label}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 16**8 * 1e-6


def choose_hard_absent_label(row: dict[str, Any], categories: list[str], cooc: dict[str, Counter[str]]) -> dict[str, Any]:
    target = row["target_category"]
    residuals = [c for c in row.get("residual_object_classes", []) if c != target]
    annotated = {target, *residuals}
    context = sorted(set(residuals)) or [target]
    candidates = [cat for cat in categories if cat not in annotated]
    if not candidates:
        candidates = [cat for cat in categories if cat != target]

    best_label = candidates[0]
    best_score = -1.0
    best_parts: dict[str, float] = {}
    for cand in candidates:
        context_score = sum(math.log1p(cooc.get(ctx, Counter()).get(cand, 0)) for ctx in context)
        target_score = 0.25 * math.log1p(cooc.get(target, Counter()).get(cand, 0))
        score = context_score + target_score + stable_jitter(row["row_id"], cand)
        if score > best_score:
            best_label = cand
            best_score = score
            best_parts = {
                "context_score": context_score,
                "target_score": target_score,
                "num_context_categories": len(context),
            }
    return {
        "label": best_label,
        "score": best_score,
        "context_categories": context,
        **best_parts,
    }


def yes_indicator(record: dict[str, Any]) -> int | None:
    parsed = record.get("parsed", {})
    if parsed.get("status") != "ok":
        return None
    if parsed.get("answer") == "yes":
        return 1
    if parsed.get("answer") == "no":
        return 0
    return None


def main() -> int:
    args = parse_args()
    base_output = Path(args.base_output)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(base_output / "rows.jsonl")
    if args.num_rows is not None:
        rows = rows[: args.num_rows]
    base_metrics = json.loads((base_output / "metrics.json").read_text(encoding="utf-8"))
    categories, cooc = load_coco_category_sets(Path(args.ann_file))

    rows_out = out_dir / "rows.jsonl"
    outputs_out = out_dir / "model_outputs.jsonl"
    existing = read_jsonl(outputs_out) if outputs_out.exists() else []
    done = {record["row_id"] for record in existing}
    pending = [row for row in rows if row["row_id"] not in done]

    labels: list[dict[str, Any]] = []
    for row in rows:
        choice = choose_hard_absent_label(row, categories, cooc)
        labels.append(
            {
                "row_id": row["row_id"],
                "image_id": row["image_id"],
                "target_category": row["target_category"],
                "hard_absent_label": choice["label"],
                "hard_absent_score": choice["score"],
                "context_categories": "|".join(choice["context_categories"]),
                "context_score": choice["context_score"],
                "target_score": choice["target_score"],
                "view_path": row["views"]["target_erased"]["path"],
            }
        )

    with (out_dir / "hard_absent_labels.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(labels[0].keys()))
        writer.writeheader()
        writer.writerows(labels)
    append_jsonl(rows_out, [])  # ensure parent exists
    rows_out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")

    if pending:
        if args.model == "internvl":
            vlm = InternVLVLM(
                args.model_id,
                device=args.device,
                max_new_tokens=8,
                local_files_only=args.local_files_only,
            )
        else:
            vlm = LocalHfVLM(
                args.model_id,
                device=args.device,
                max_new_tokens=8,
                local_files_only=args.local_files_only,
            )
        label_by_row = {row["row_id"]: label for row, label in zip(rows, labels)}
        new_records: list[dict[str, Any]] = []
        for idx, row in enumerate(pending, start=1):
            label_record = label_by_row[row["row_id"]]
            label = label_record["hard_absent_label"]
            view = row["views"]["target_erased"]
            prompt = yes_no_prompt(label)
            raw = vlm.generate(view["path"], prompt)
            record = {
                "row_id": row["row_id"],
                "image_id": row["image_id"],
                "target_category": row["target_category"],
                "target_annotation_id": row.get("target_annotation_id"),
                "view": "target_erased",
                "view_type": "target_erased",
                "view_path": view["path"],
                "task": "hard_absent_control",
                "prompt": prompt,
                "raw_output": raw,
                "parsed": parse_yes_no(raw),
                "hard_absent_label": label,
                "hard_absent_score": label_record["hard_absent_score"],
                "context_categories": label_record["context_categories"],
            }
            new_records.append(record)
            if len(new_records) >= 25:
                append_jsonl(outputs_out, new_records)
                new_records.clear()
                print(f"completed {len(done) + idx}/{len(rows)}", flush=True)
        if new_records:
            append_jsonl(outputs_out, new_records)

    outputs = read_jsonl(outputs_out)
    vals = [yes_indicator(record) for record in outputs if yes_indicator(record) is not None]
    ambiguous = [record for record in outputs if record.get("parsed", {}).get("status") != "ok"]
    yes_count = sum(vals)
    rate = yes_count / len(vals) if vals else None
    true_target = base_metrics.get("target_erased_false_yes_rate")
    random_absent = base_metrics.get("target_erased_random_absent_false_yes_rate")

    metrics = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_output": str(base_output),
        "model": args.model_id,
        "num_rows": len(rows),
        "num_completed": len(outputs),
        "hard_absent_false_yes_rate": rate,
        "hard_absent_yes_count": yes_count,
        "hard_absent_total": len(vals),
        "hard_absent_ambiguous_count": len(ambiguous),
        "hard_absent_ambiguous_rate": len(ambiguous) / len(outputs) if outputs else None,
        "target_erased_true_target_false_yes_rate": true_target,
        "random_absent_false_yes_rate": random_absent,
        "true_target_minus_hard_absent_gap": true_target - rate if true_target is not None and rate is not None else None,
        "hard_absent_minus_random_absent_gap": rate - random_absent if random_absent is not None and rate is not None else None,
        "selection_rule": "highest COCO val2017 image-level co-occurrence with residual scene categories, excluding target and annotated categories",
        "rows_path": str(rows_out),
        "model_outputs_path": str(outputs_out),
        "labels_path": str(out_dir / "hard_absent_labels.csv"),
    }
    write_json(out_dir / "metrics.json", metrics)

    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
