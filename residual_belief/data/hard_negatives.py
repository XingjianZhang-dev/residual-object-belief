from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def coco_cooccurrence(
    annotation_file: str | Path,
) -> tuple[list[str], dict[str, Counter[str]]]:
    coco = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
    category_by_id = {int(row["id"]): row["name"] for row in coco["categories"]}
    categories = [
        row["name"] for row in sorted(coco["categories"], key=lambda item: int(item["id"]))
    ]
    by_image: dict[int, set[str]] = defaultdict(set)
    for annotation in coco["annotations"]:
        if annotation.get("iscrowd", 0):
            continue
        by_image[int(annotation["image_id"])].add(
            category_by_id[int(annotation["category_id"])]
        )
    cooccurrence = {category: Counter() for category in categories}
    for present in by_image.values():
        for left in present:
            for right in present:
                if left != right:
                    cooccurrence[left][right] += 1
    return categories, cooccurrence


def _stable_jitter(row_id: str, label: str) -> float:
    digest = hashlib.sha256(f"{row_id}:{label}:hard-absent".encode()).hexdigest()
    return int(digest[:12], 16) / float(16**12) * 1e-8


def choose_hard_absent_label(
    row: dict[str, Any],
    categories: list[str],
    cooccurrence: dict[str, Counter[str]],
) -> dict[str, Any]:
    return rank_hard_absent_labels(row, categories, cooccurrence, k=1)[0]


def rank_hard_absent_labels(
    row: dict[str, Any],
    categories: list[str],
    cooccurrence: dict[str, Counter[str]],
    k: int,
) -> list[dict[str, Any]]:
    if k < 1:
        raise ValueError("k must be positive")
    target = row["target_category"]
    residuals = sorted(set(row.get("residual_object_classes", [])) - {target})
    annotated = {target, *residuals}
    context = residuals or [target]
    candidates = [category for category in categories if category not in annotated]
    if not candidates:
        raise ValueError(f"No absent category for row {row['row_id']}")
    scored = []
    for candidate in candidates:
        context_score = sum(
            math.log1p(cooccurrence.get(label, Counter()).get(candidate, 0))
            for label in context
        )
        target_score = 0.25 * math.log1p(
            cooccurrence.get(target, Counter()).get(candidate, 0)
        )
        score = context_score + target_score + _stable_jitter(row["row_id"], candidate)
        scored.append((score, candidate, context_score, target_score))
    ranked = sorted(scored, reverse=True)[:k]
    return [
        {
            "label": label,
            "score": float(score),
            "context_score": float(context_score),
            "target_score": float(target_score),
            "context_categories": context,
            "selection_uses_model_outputs": False,
            "rank": rank,
        }
        for rank, (score, label, context_score, target_score) in enumerate(
            ranked, start=1
        )
    ]
