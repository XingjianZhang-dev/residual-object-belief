#!/usr/bin/env python
"""Build the detector-verified cohort from the audit of target uniqueness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_audit(
    rows: list[dict[str, Any]], coco: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    annotation_by_id: dict[int, dict[str, Any]] = {}
    for annotation in coco["annotations"]:
        annotations_by_image[int(annotation["image_id"])].append(annotation)
        annotation_by_id[int(annotation["id"])] = annotation

    strict_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for row in rows:
        image_id = int(row["image_id"])
        category_id = int(row["target_category_id"])
        target_id = int(row["target_annotation_id"])
        target = annotation_by_id.get(target_id)
        if target is None:
            raise ValueError(f"Missing target annotation {target_id} for row {row['row_id']}")
        if int(target["image_id"]) != image_id or int(target["category_id"]) != category_id:
            raise ValueError(f"Target metadata mismatch for row {row['row_id']}")
        matching = [
            ann
            for ann in annotations_by_image[image_id]
            if int(ann["category_id"]) == category_id
        ]
        strict = len(matching) == 1 and int(matching[0]["id"]) == target_id
        audit = {
            "row_id": row["row_id"],
            "image_id": image_id,
            "target_annotation_id": target_id,
            "target_category_id": category_id,
            "target_category": row["target_category"],
            "all_coco_target_category_annotation_count": len(matching),
            "other_same_category_annotation_ids": sorted(
                int(ann["id"]) for ann in matching if int(ann["id"]) != target_id
            ),
            "other_same_category_crowd_count": sum(
                bool(ann.get("iscrowd", 0))
                for ann in matching
                if int(ann["id"]) != target_id
            ),
            "strict_all_coco_unique": strict,
            "selection_uses_vlm_outputs": False,
        }
        audit_rows.append(audit)
        if strict:
            strict_row = dict(row)
            strict_row["semantic_uniqueness_filter"] = "all_coco_annotations_count_eq_1"
            strict_row["selection_uses_vlm_outputs"] = False
            strict_rows.append(strict_row)
    return strict_rows, audit_rows


def main() -> int:
    args = parse_args()
    rows_path = Path(args.rows)
    annotations_path = Path(args.annotations)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(rows_path)
    coco = json.loads(annotations_path.read_text(encoding="utf-8"))
    strict_rows, audit_rows = build_audit(rows, coco)
    strict_path = out_dir / "strict_all_coco_rows.jsonl"
    audit_path = out_dir / "semantic_uniqueness_audit.jsonl"
    write_jsonl(strict_path, strict_rows)
    write_jsonl(audit_path, audit_rows)
    counts = Counter(row["all_coco_target_category_annotation_count"] for row in audit_rows)
    excluded_by_category = Counter(
        row["target_category"] for row in audit_rows if not row["strict_all_coco_unique"]
    )
    manifest = {
        "input_rows": len(rows),
        "strict_rows": len(strict_rows),
        "excluded_rows": len(rows) - len(strict_rows),
        "strict_retained_fraction": len(strict_rows) / len(rows) if rows else None,
        "target_category_annotation_count_histogram": {
            str(key): value for key, value in sorted(counts.items())
        },
        "excluded_by_target_category": dict(sorted(excluded_by_category.items())),
        "selection_uses_vlm_outputs": False,
        "criterion": "exactly one target-category annotation across all COCO annotations, including crowd and malformed-mask records",
        "input_rows_sha256": sha256(rows_path),
        "annotations_sha256": sha256(annotations_path),
        "strict_rows_sha256": sha256(strict_path),
        "audit_sha256": sha256(audit_path),
    }
    (out_dir / "semantic_uniqueness_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
