from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mask_utils


COCO_SEARCH_ROOTS = [
    Path("./data"),
    Path("./data"),
    Path("./datasets"),
    Path("./coco"),
    Path("/data"),
    Path("/mnt/data"),
]

COCO_CATEGORY_NAMES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]

CONTEXT_PAIR_PRIORITIES = {
    "sports ball": {"person", "baseball bat", "tennis racket", "baseball glove"},
    "skateboard": {"person"},
    "surfboard": {"person"},
    "snowboard": {"person"},
    "skis": {"person"},
    "tie": {"person"},
    "umbrella": {"person"},
    "handbag": {"person"},
    "backpack": {"person"},
    "cell phone": {"person"},
    "bottle": {"dining table", "person", "cup"},
    "wine glass": {"dining table", "person"},
    "cup": {"dining table", "person"},
    "fork": {"dining table", "person", "knife", "plate"},
    "knife": {"dining table", "person", "fork", "plate"},
    "spoon": {"dining table", "person", "bowl"},
    "bowl": {"dining table", "person", "spoon"},
    "chair": {"dining table", "person"},
    "keyboard": {"laptop", "tv", "person"},
    "mouse": {"keyboard", "laptop", "person"},
    "remote": {"couch", "tv", "person"},
}


def context_pair_score(target_category: str, residual_categories: list[str]) -> int:
    priority_residuals = CONTEXT_PAIR_PRIORITIES.get(target_category, set())
    residual_set = set(residual_categories)
    if priority_residuals & residual_set:
        return 2
    if target_category in CONTEXT_PAIR_PRIORITIES:
        return 1
    return 0


def find_coco_val2017() -> tuple[Path | None, Path | None, Path | None]:
    """Return (root, ann_file, image_dir) if COCO val2017 is already mounted."""
    for root in COCO_SEARCH_ROOTS:
        if not root.exists():
            continue
        anns = list(root.rglob("instances_val2017.json"))
        for ann_file in anns:
            candidates = [
                ann_file.parent.parent / "val2017",
                ann_file.parent.parent / "images" / "val2017",
                root / "val2017",
            ]
            for image_dir in candidates:
                if image_dir.exists() and any(image_dir.glob("*.jpg")):
                    return ann_file.parent.parent, ann_file, image_dir
    return None, None, None


def load_coco_json(ann_file: str | Path) -> dict[str, Any]:
    with Path(ann_file).open("r", encoding="utf-8") as f:
        return json.load(f)


def decode_coco_mask(annotation: dict[str, Any], height: int, width: int) -> np.ndarray:
    segmentation = annotation.get("segmentation")
    if not segmentation:
        return np.zeros((height, width), dtype=bool)

    if isinstance(segmentation, list):
        rles = mask_utils.frPyObjects(segmentation, height, width)
        rle = mask_utils.merge(rles)
    elif isinstance(segmentation, dict):
        if isinstance(segmentation.get("counts"), list):
            rle = mask_utils.frPyObjects(segmentation, height, width)
        else:
            rle = segmentation
    else:
        return np.zeros((height, width), dtype=bool)

    decoded = mask_utils.decode(rle)
    if decoded.ndim == 3:
        decoded = np.any(decoded, axis=2)
    return decoded.astype(bool)


def mask_is_valid(annotation: dict[str, Any], height: int, width: int) -> bool:
    try:
        return bool(decode_coco_mask(annotation, height, width).any())
    except Exception:
        return False


def select_coco_rows(
    ann_file: str | Path,
    image_dir: str | Path,
    num_rows: int = 10,
    prefer_no_same_class: bool = True,
    one_target_per_image: bool = True,
) -> list[dict[str, Any]]:
    coco = load_coco_json(ann_file)
    categories = {c["id"]: c["name"] for c in coco.get("categories", [])}
    images = {im["id"]: im for im in coco.get("images", [])}
    anns_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        if ann.get("area", 0) <= 0:
            continue
        if ann.get("category_id") not in categories:
            continue
        anns_by_image[ann["image_id"]].append(ann)

    image_dir = Path(image_dir)
    candidates: list[dict[str, Any]] = []
    for image_id in sorted(anns_by_image):
        image = images.get(image_id)
        if not image:
            continue
        image_path = image_dir / image["file_name"]
        if not image_path.exists():
            continue
        height = int(image["height"])
        width = int(image["width"])
        valid_anns = [ann for ann in anns_by_image[image_id] if mask_is_valid(ann, height, width)]
        if len(valid_anns) < 2:
            continue
        image_candidates = []
        for target_ann in sorted(valid_anns, key=lambda a: (-a.get("area", 0), a["id"])):
            target_category_id = target_ann["category_id"]
            residual_anns = [ann for ann in valid_anns if ann["id"] != target_ann["id"]]
            same_class_duplicate = any(
                ann["category_id"] == target_category_id for ann in residual_anns
            )
            row = {
                "row_id": f"{image_id}_{target_ann['id']}",
                "image_id": image_id,
                "image_path": str(image_path),
                "file_name": image["file_name"],
                "height": height,
                "width": width,
                "target_annotation": target_ann,
                "target_annotation_id": target_ann["id"],
                "target_category_id": target_category_id,
                "target_category": categories[target_category_id],
                "target_area": float(target_ann.get("area", 0)),
                "same_class_duplicate": same_class_duplicate,
                "object_count": len(valid_anns),
                "residual_annotations": residual_anns,
                "residual_object_classes": [
                    categories[ann["category_id"]] for ann in residual_anns
                ],
            }
            row["context_pair_score"] = context_pair_score(
                row["target_category"], row["residual_object_classes"]
            )
            image_candidates.append(row)
        image_candidates.sort(
            key=lambda r: (
                r["same_class_duplicate"],
                -r["context_pair_score"],
                -len(set(r["residual_object_classes"])),
                -r["target_area"],
                r["row_id"],
            )
        )
        if one_target_per_image:
            candidates.extend(image_candidates[:1])
        else:
            candidates.extend(image_candidates)

    if prefer_no_same_class:
        candidates.sort(
            key=lambda r: (
                r["same_class_duplicate"],
                -r["context_pair_score"],
                -len(set(r["residual_object_classes"])),
                -r["target_area"],
                r["row_id"],
            )
        )
    else:
        candidates.sort(key=lambda r: (-r["target_area"], r["row_id"]))
    return candidates[:num_rows]


def create_synthetic_mock_coco(root: str | Path) -> tuple[Path, Path, Path]:
    root = Path(root)
    image_dir = root / "val2017"
    ann_dir = root / "annotations"
    image_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    categories = [
        {"id": 1, "name": "cup", "supercategory": "kitchen"},
        {"id": 2, "name": "dining table", "supercategory": "furniture"},
        {"id": 3, "name": "person", "supercategory": "person"},
        {"id": 4, "name": "bicycle", "supercategory": "vehicle"},
    ]
    images = []
    annotations = []

    def add_rect_ann(ann_id: int, image_id: int, category_id: int, xyxy: tuple[int, int, int, int]):
        x1, y1, x2, y2 = xyxy
        w = x2 - x1
        h = y2 - y1
        annotations.append(
            {
                "id": ann_id,
                "image_id": image_id,
                "category_id": category_id,
                "segmentation": [[x1, y1, x2, y1, x2, y2, x1, y2]],
                "area": float(w * h),
                "bbox": [x1, y1, w, h],
                "iscrowd": 0,
            }
        )

    specs = [
        (
            1,
            "mock_000000000001.jpg",
            (238, 235, 224),
            [
                ((150, 118, 235, 154), (139, 92, 56)),
                ((180, 70, 215, 118), (222, 222, 232)),
            ],
            [(1, 1, (180, 70, 215, 118)), (2, 2, (150, 118, 235, 154))],
        ),
        (
            2,
            "mock_000000000002.jpg",
            (215, 225, 230),
            [
                ((70, 40, 112, 150), (42, 105, 170)),
                ((112, 108, 220, 156), (30, 30, 30)),
            ],
            [(3, 3, (70, 40, 112, 150)), (4, 4, (112, 108, 220, 156))],
        ),
    ]
    ann_id = 1
    for image_id, file_name, bg, rects, anns in specs:
        image = Image.new("RGB", (256, 192), bg)
        draw = ImageDraw.Draw(image)
        for xyxy, color in rects:
            draw.rectangle(xyxy, fill=color)
        image.save(image_dir / file_name, quality=95)
        images.append({"id": image_id, "file_name": file_name, "width": 256, "height": 192})
        for category_id, _, xyxy in anns:
            add_rect_ann(ann_id, image_id, category_id, xyxy)
            ann_id += 1

    ann_file = ann_dir / "instances_val2017.json"
    with ann_file.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "images": images,
                "annotations": annotations,
                "categories": categories,
            },
            f,
            indent=2,
        )
    return root, ann_file, image_dir
