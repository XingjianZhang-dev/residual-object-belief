#!/usr/bin/env python
"""Attribution-stage control: the same interventions scored for a category absent from the image.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from residual_belief.models.hf_vlm import ScoredHfVLM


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
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-rows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def deterministic_choice(values: list[int], key: str) -> int:
    digest = hashlib.sha256(key.encode()).hexdigest()
    return values[int(digest[:16], 16) % len(values)]


def build_controls(
    rows: list[dict[str, Any]], coco: dict[str, Any], image_dir: Path
) -> list[dict[str, Any]]:
    categories = {int(item["id"]): item for item in coco["categories"]}
    image_info = {int(item["id"]): item for item in coco["images"]}
    present_by_image: dict[int, set[int]] = defaultdict(set)
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        present_by_image[int(ann["image_id"])].add(int(ann["category_id"]))
    category_ids = sorted(categories)
    counts = {category_id: 0 for category_id in category_ids}
    cooccurrence: dict[tuple[int, int], int] = defaultdict(int)
    for present in present_by_image.values():
        for left in present:
            counts[left] += 1
            for right in present:
                cooccurrence[(left, right)] += 1

    controls: list[dict[str, Any]] = []
    for row in rows:
        image_id = int(row["image_id"])
        target_id = int(row["target_category_id"])
        present = present_by_image[image_id]
        absent = [category_id for category_id in category_ids if category_id not in present]
        random_id = deterministic_choice(absent, f"{row['row_id']}:random-absent")
        target_super = categories[target_id].get("supercategory")
        same_super = [
            category_id
            for category_id in absent
            if categories[category_id].get("supercategory") == target_super
        ]
        hard_pool = same_super or absent

        def context_score(candidate: int) -> tuple[float, int]:
            # Smoothed P(candidate | each visible category), averaged in log space.
            values = [
                math.log((cooccurrence[(visible, candidate)] + 0.5) / (counts[visible] + 1.0))
                for visible in present
            ]
            return (sum(values) / max(1, len(values)), -candidate)

        hard_id = max(hard_pool, key=context_score)
        image = image_info[image_id]
        for control_type, category_id in [
            ("random_absent", random_id),
            ("context_hard_absent", hard_id),
        ]:
            controls.append(
                {
                    "row_id": row["row_id"],
                    "image_id": image_id,
                    "image_path": str(image_dir / image["file_name"]),
                    "target_category": row["target_category"],
                    "absent_category_id": category_id,
                    "absent_category": categories[category_id]["name"],
                    "control_type": control_type,
                    "hard_pool": "same_supercategory" if same_super else "context_all_categories",
                    "selection_uses_model_outputs": False,
                }
            )
    return controls


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(Path(args.rows_file))
    if args.num_rows is not None:
        rows = rows[: args.num_rows]
    coco = json.loads(Path(args.ann_file).read_text(encoding="utf-8"))
    controls = build_controls(rows, coco, Path(args.image_dir))
    output_path = out_dir / "absent_scores.jsonl"
    completed: set[tuple[str, str, str]] = set()
    if output_path.exists():
        for record in read_jsonl(output_path):
            completed.add((record["row_id"], record["control_type"], record["prompt_id"]))
    tasks = []
    for control in controls:
        for prompt_id, template in PROMPTS.items():
            if (control["row_id"], control["control_type"], prompt_id) in completed:
                continue
            tasks.append((control, prompt_id, template.format(target=control["absent_category"])))

    model = ScoredHfVLM(args.model_id, local_files_only=args.local_files_only)
    for start in tqdm(range(0, len(tasks), args.batch_size), desc="absent-controls"):
        batch = tasks[start : start + args.batch_size]
        scores = model.score_batch(
            [item[0]["image_path"] for item in batch], [item[2] for item in batch]
        )
        append_jsonl(
            output_path,
            [
                {
                    **control,
                    "prompt_id": prompt_id,
                    "prompt": prompt,
                    "model_id": args.model_id,
                    **score,
                }
                for (control, prompt_id, prompt), score in zip(batch, scores)
            ],
        )

    data = pd.DataFrame(read_jsonl(output_path))
    summary = (
        data.groupby(["model_id", "control_type", "prompt_id"])
        .agg(
            rows=("row_id", "nunique"),
            false_yes_rate=("p_yes", lambda values: float((values >= 0.5).mean())),
            mean_p_yes=("p_yes", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "absent_summary.csv", index=False)
    manifest = {
        "rows": len(rows),
        "controls": len(controls),
        "score_records": len(data),
        "selection_uses_model_outputs": False,
        "random_absent": "deterministic uniform over COCO categories absent from the image",
        "hard_absent": "highest val-set co-occurrence likelihood; same target supercategory when possible",
    }
    (out_dir / "absent_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
