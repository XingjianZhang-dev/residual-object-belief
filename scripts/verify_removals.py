#!/usr/bin/env python
r"""Verification of target removals by three detectors independent of the audited models.

Usage:
  python scripts/verify_removals.py --views $WORK/measurement/qwen25vl7b__bbox_mean/views.jsonl \
      --views $WORK/measurement/qwen25vl7b__photoreal_objectclear/views.jsonl ... \
      --rows-file data/cohorts/coco_verified_286.jsonl --out-dir $WORK/verification \
      --damoyolo-dir $MODELS_DIR/cv_tinynas_object-detection_damoyolo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief import analysis, cohorts, configs, detect, stages  # noqa: E402
from residual_belief.io import append_jsonl, done_keys, read_jsonl, write_json_atomic, write_jsonl_atomic  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", action="append", required=True)
    parser.add_argument("--rows-file", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ann-file", default=str(configs.ANN_FILE))
    parser.add_argument("--image-dir", default=str(configs.IMAGE_DIR))
    parser.add_argument("--damoyolo-dir", default=None)
    parser.add_argument("--verifiers", default="damoyolo,owlv2,mask2former")
    args = parser.parse_args(argv)
    out = Path(args.out_dir)
    rows = {r["row_id"]: r for r in cohorts.load_rows(Path(args.rows_file), Path(args.ann_file), Path(args.image_dir), None)}
    decode = stages.coco_rows().decode_coco_mask
    dilate = stages.target_renderer().dilate_mask
    verifiers = []
    for name in args.verifiers.split(","):
        if name == "damoyolo":
            verifiers.append(detect.DamoYolo(args.damoyolo_dir))
        elif name == "owlv2":
            verifiers.append(detect.OwlV2())
        elif name == "mask2former":
            verifiers.append(detect.Mask2FormerPanoptic())
    path = out / "detections.jsonl"
    done = done_keys(path, ["erasure", "row_id", "view_type", "verifier"])
    for views_file in args.views:
        for view in read_jsonl(views_file):
            if view["view_type"] not in {"observed", "target_erased"} or view["row_id"] not in rows:
                continue
            row = rows[view["row_id"]]
            region = dilate(decode(row["target_annotation"], int(row["height"]), int(row["width"])), 0.04)
            records = []
            for verifier in verifiers:
                key = (view["erasure"], view["row_id"], view["view_type"], verifier.name)
                if key in done:
                    continue
                result = verifier.detect(view["path"], view["target_category"], region)
                records.append({"erasure": view["erasure"], "row_id": view["row_id"], "view_type": view["view_type"],
                                "target_category": view["target_category"], "verifier": verifier.name,
                                "path": view["path"], **result})
            append_jsonl(path, records)
    data = pd.DataFrame(read_jsonl(path))
    wide = data.pivot_table(index=["erasure", "row_id", "verifier"], columns="view_type", values="detected", aggfunc="first").reset_index()
    summary = {}
    for (erasure, verifier), group in wide.groupby(["erasure", "verifier"]):
        grounded = group[group.observed.astype(bool)]
        leaks = int(grounded.target_erased.astype(bool).sum())
        summary[f"{erasure}|{verifier}"] = {
            "images": int(len(group)),
            "observed_recall": float(group.observed.astype(bool).mean()),
            "grounded_images": int(len(grounded)),
            "post_removal_detection": leaks / len(grounded) if len(grounded) else None,
            "wilson95": analysis.wilson_interval(leaks, int(len(grounded))),
        }
    erased = wide.pivot_table(index=["erasure", "row_id"], columns="verifier", values="target_erased", aggfunc="first")
    verified = erased[~erased.astype(bool).any(axis=1)].reset_index()[["erasure", "row_id"]]
    write_jsonl_atomic(out / "verified_removals.jsonl", verified.to_dict(orient="records"))
    write_json_atomic(out / "verification_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
