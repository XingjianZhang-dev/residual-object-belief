#!/usr/bin/env python
"""Select COCO targets and their surviving objects for the attribution stage.
"""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from pycocotools import mask as mask_utils


ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMAGE_URL = "http://images.cocodataset.org/val2017/{file_name}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", required=True)
    parser.add_argument(
        "--source-ann-file",
        help="Use an existing instances_val2017.json instead of downloading annotations.",
    )
    parser.add_argument(
        "--source-image-dir",
        help="Use an existing val2017 image directory instead of downloading selected images.",
    )
    parser.add_argument("--population-rows", type=int, default=2000)
    parser.add_argument("--stratified-rows", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--min-area-frac", type=float, default=0.002)
    parser.add_argument("--max-area-frac", type=float, default=0.40)
    parser.add_argument("--max-objects", type=int, default=12)
    return parser.parse_args()


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(url, partial)
            partial.replace(path)
            return
        except Exception:
            partial.unlink(missing_ok=True)
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def valid_segmentation(ann: dict[str, Any], height: int, width: int) -> bool:
    segmentation = ann.get("segmentation")
    if not segmentation:
        return False
    try:
        if isinstance(segmentation, list):
            rle = mask_utils.merge(mask_utils.frPyObjects(segmentation, height, width))
        elif isinstance(segmentation, dict) and isinstance(segmentation.get("counts"), list):
            rle = mask_utils.frPyObjects(segmentation, height, width)
        else:
            rle = segmentation
        return bool(mask_utils.area(rle) > 0)
    except Exception:
        return False


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_candidates(
    coco: dict[str, Any], min_area_frac: float, max_area_frac: float, max_objects: int
) -> list[dict[str, Any]]:
    categories = {int(c["id"]): c["name"] for c in coco["categories"]}
    images = {int(im["id"]): im for im in coco["images"]}
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0) or float(ann.get("area", 0)) <= 0:
            continue
        by_image[int(ann["image_id"])].append(ann)

    candidates: list[dict[str, Any]] = []
    for image_id, anns in by_image.items():
        image = images[image_id]
        height, width = int(image["height"]), int(image["width"])
        valid = [a for a in anns if valid_segmentation(a, height, width)]
        if not 2 <= len(valid) <= max_objects:
            continue
        category_counts: dict[int, int] = defaultdict(int)
        for ann in valid:
            category_counts[int(ann["category_id"])] += 1
        for target in valid:
            category_id = int(target["category_id"])
            if category_counts[category_id] != 1:
                continue
            area_frac = float(target["area"]) / float(height * width)
            if not min_area_frac <= area_frac <= max_area_frac:
                continue
            residuals = [a for a in valid if int(a["id"]) != int(target["id"])]
            residual_categories = sorted({categories[int(a["category_id"])] for a in residuals})
            if not residual_categories:
                continue
            candidates.append(
                {
                    "row_id": f"{image_id}_{target['id']}",
                    "image_id": image_id,
                    "file_name": image["file_name"],
                    "target_annotation_id": int(target["id"]),
                    "target_category_id": category_id,
                    "target_category": categories[category_id],
                    "target_area": float(target["area"]),
                    "target_area_frac": area_frac,
                    "object_count": len(valid),
                    "residual_object_classes": residual_categories,
                    "selection_outcome_blind": True,
                }
            )
    return candidates


def one_per_image(candidates: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        grouped[int(row["image_id"])].append(row)
    selected = []
    for image_id in sorted(grouped):
        rows = sorted(grouped[image_id], key=lambda row: row["row_id"])
        selected.append(rows[rng.randrange(len(rows))])
    return selected


def stratified_sample(
    candidates: list[dict[str, Any]], n: int, rng: random.Random
) -> list[dict[str, Any]]:
    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        pools[row["target_category"]].append(row)
    for pool in pools.values():
        rng.shuffle(pool)
    categories = sorted(pools)
    chosen: list[dict[str, Any]] = []
    used_images: set[int] = set()
    cursor = {category: 0 for category in categories}
    while len(chosen) < n:
        progress = False
        for category in categories:
            pool = pools[category]
            while cursor[category] < len(pool):
                row = pool[cursor[category]]
                cursor[category] += 1
                if int(row["image_id"]) in used_images:
                    continue
                chosen.append(row)
                used_images.add(int(row["image_id"]))
                progress = True
                break
            if len(chosen) >= n:
                break
        if not progress:
            break
    return chosen


def main() -> int:
    args = parse_args()
    root = Path(args.out_root)
    if bool(args.source_ann_file) != bool(args.source_image_dir):
        raise ValueError("Provide both --source-ann-file and --source-image-dir, or neither")
    if args.source_ann_file:
        full_ann = Path(args.source_ann_file)
        image_dir = Path(args.source_image_dir)
        if not full_ann.is_file():
            raise FileNotFoundError(full_ann)
        if not image_dir.is_dir():
            raise FileNotFoundError(image_dir)
    else:
        archive = root / "downloads" / "annotations_trainval2017.zip"
        full_ann = root / "annotations" / "instances_val2017.json"
        download(ANN_URL, archive)
        if not full_ann.exists():
            full_ann.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive) as zf:
                with zf.open("annotations/instances_val2017.json") as source:
                    full_ann.write_bytes(source.read())
        image_dir = root / "val2017"
    coco = json.loads(full_ann.read_text(encoding="utf-8"))
    candidates = build_candidates(
        coco, args.min_area_frac, args.max_area_frac, args.max_objects
    )
    population_rng = random.Random(args.seed)
    population_pool = one_per_image(candidates, population_rng)
    population_rng.shuffle(population_pool)
    # Copy records because the two splits may reference the same candidate;
    # split-specific metadata must never alias across lists.
    population = [dict(row) for row in population_pool[: args.population_rows]]
    stratified = [
        dict(row)
        for row in stratified_sample(
            candidates, args.stratified_rows, random.Random(args.seed + 1)
        )
    ]
    for row in population:
        row["split"] = "population"
        row["selection_seed"] = args.seed
    for row in stratified:
        row["split"] = "category_stratified"
        row["selection_seed"] = args.seed + 1
    population_image_ids = {int(row["image_id"]) for row in population}
    stratified_disjoint = [
        {
            **row,
            "split": "category_stratified_image_disjoint",
            "disjoint_from_population_by": "image_id",
        }
        for row in stratified
        if int(row["image_id"]) not in population_image_ids
    ]
    write_jsonl(root / "population_rows.jsonl", population)
    write_jsonl(root / "stratified_rows.jsonl", stratified)
    write_jsonl(root / "stratified_disjoint_rows.jsonl", stratified_disjoint)

    unique_rows = {int(row["image_id"]): row for row in population + stratified}
    if not args.source_image_dir:
        image_dir.mkdir(parents=True, exist_ok=True)
        for index, row in enumerate(unique_rows.values(), start=1):
            download(IMAGE_URL.format(file_name=row["file_name"]), image_dir / row["file_name"])
            if index % 100 == 0:
                print(f"downloaded {index}/{len(unique_rows)} images", flush=True)
    else:
        missing = [row["file_name"] for row in unique_rows.values() if not (image_dir / row["file_name"]).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} selected COCO images are missing; first: {missing[0]}")

    manifest = {
        "selection_seed": args.seed,
        "selection_uses_model_outputs": False,
        "candidate_rows": len(candidates),
        "population_rows": len(population),
        "stratified_rows": len(stratified),
        "stratified_image_disjoint_rows": len(stratified_disjoint),
        "stratified_image_disjoint_categories": len(
            {row["target_category"] for row in stratified_disjoint}
        ),
        "stratified_disjoint_has_zero_population_image_overlap": not bool(
            population_image_ids
            & {int(row["image_id"]) for row in stratified_disjoint}
        ),
        "unique_images": len(unique_rows),
        "source_annotation_file": str(full_ann.resolve()),
        "source_image_dir": str(image_dir.resolve()),
        "filters": {
            "unique_target_category_within_image": True,
            "min_area_frac": args.min_area_frac,
            "max_area_frac": args.max_area_frac,
            "max_objects": args.max_objects,
            "at_least_one_residual_object": True,
        },
    }
    (root / "selection_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
