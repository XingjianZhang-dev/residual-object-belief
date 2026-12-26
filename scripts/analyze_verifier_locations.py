#!/usr/bin/env python
r"""Where the detectors find the target after its removal: within the edited region or elsewhere in the image.

Usage:
  python scripts/analyze_verifier_locations.py --verification-dir $WORK/verification --rows-file data/cohorts/coco_verified_286.jsonl \
      --damoyolo-dir $MODELS_DIR/cv_tinynas_object-detection_damoyolo
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief import cohorts, configs, detect, stages  # noqa: E402
from residual_belief.io import append_jsonl, done_keys, read_jsonl, write_json_atomic  # noqa: E402


def iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def best_box_damoyolo(verifier, path: str, target: str):
    from modelscope.outputs import OutputKeys

    result = verifier.pipe(path)
    best, box = 0.0, None
    for label, score, b in zip(result.get(OutputKeys.LABELS, []), result.get(OutputKeys.SCORES, []), result.get(OutputKeys.BOXES, [])):
        if detect.matches_target(label, target) and float(score) > best:
            best, box = float(score), [float(v) for v in b]
    return best, box


def best_box_owlv2(verifier, path: str, target: str):
    from PIL import Image

    image = Image.open(path).convert("RGB")
    inputs = verifier.processor(text=[[f"a photo of a {target}"]], images=image, return_tensors="pt").to(verifier.device)
    with verifier.torch.inference_mode():
        outputs = verifier.model(**inputs)
    size = max(image.size)  # boxes refer to the padded square, whose origin is the image's origin
    sizes = verifier.torch.tensor([[size, size]], device=verifier.device)
    result = verifier.processor.post_process_object_detection(outputs=outputs, threshold=0.0, target_sizes=sizes)[0]
    scores = result["scores"].float().cpu().numpy()
    if not scores.size:
        return 0.0, None
    k = int(scores.argmax())
    return float(scores[k]), [float(v) for v in result["boxes"][k].float().cpu().numpy()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verification-dir", required=True)
    parser.add_argument("--rows-file", required=True)
    parser.add_argument("--damoyolo-dir", required=True)
    parser.add_argument("--ann-file", default=str(configs.ANN_FILE))
    parser.add_argument("--image-dir", default=str(configs.IMAGE_DIR))
    args = parser.parse_args(argv)
    verification_dir = Path(args.verification_dir)
    rows = {r["row_id"]: r for r in cohorts.load_rows(Path(args.rows_file), Path(args.ann_file), Path(args.image_dir), None)}
    decode = stages.coco_rows().decode_coco_mask
    dilate = stages.target_renderer().dilate_mask
    flagged = [d for d in read_jsonl(verification_dir / "detections.jsonl")
               if d["view_type"] == "target_erased" and d["detected"] and d["verifier"] in {"damoyolo", "owlv2"}]
    path = verification_dir / "detection_locations.jsonl"
    done = done_keys(path, ["erasure", "row_id", "verifier"])
    finders = {}
    for d in flagged:
        if (d["erasure"], d["row_id"], d["verifier"]) in done:
            continue
        if d["verifier"] not in finders:
            finders[d["verifier"]] = detect.DamoYolo(args.damoyolo_dir) if d["verifier"] == "damoyolo" else detect.OwlV2()
        find = best_box_damoyolo if d["verifier"] == "damoyolo" else best_box_owlv2
        score, box = find(finders[d["verifier"]], d["path"], d["target_category"])
        row = rows[d["row_id"]]
        region = dilate(decode(row["target_annotation"], int(row["height"]), int(row["width"])), 0.04)
        ys, xs = np.where(region)
        target_box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
        record = {"erasure": d["erasure"], "row_id": d["row_id"], "verifier": d["verifier"], "raw_score": d["score"],
                  "score": score, "box": box, "target_box": target_box}
        if box is not None:
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            record["iou_with_target_box"] = iou(box, target_box)
            record["centre_in_target_box"] = bool(target_box[0] <= cx <= target_box[2] and target_box[1] <= cy <= target_box[3])
            record["at_removed_region"] = bool(record["centre_in_target_box"] or record["iou_with_target_box"] >= 0.3)
        append_jsonl(path, [record])
    data = pd.DataFrame(read_jsonl(path))
    summary = {}
    for (erasure, verifier), g in data.groupby(["erasure", "verifier"]):
        g = g[g.box.notna()]
        summary[f"{erasure}|{verifier}"] = {"detections": int(len(g)), "at_removed_region": int(g.at_removed_region.sum()),
                                            "elsewhere": int((~g.at_removed_region.astype(bool)).sum()),
                                            "score_reproduced": bool((abs(g.score - g.raw_score) < 1e-4).all())}
    write_json_atomic(verification_dir / "detection_locations_summary.json", summary)
    for key, value in sorted(summary.items()):
        print(key, value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
