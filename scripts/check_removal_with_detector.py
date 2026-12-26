#!/usr/bin/env python
"""Detector check of the target removals used by the attribution stage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from modelscope.outputs import OutputKeys
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from tqdm import tqdm


ALIASES = {
    "motorcycle": {"motorcycle", "motorbike"},
    "airplane": {"airplane", "aeroplane"},
    "couch": {"couch", "sofa"},
    "tv": {"tv", "television", "tv monitor"},
    "cell phone": {"cell phone", "mobile phone", "phone"},
    "dining table": {"dining table", "table"},
    "potted plant": {"potted plant", "plant"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", action="append", required=True)
    parser.add_argument("--detector-model", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-rows", type=int, default=500)
    parser.add_argument("--threshold", type=float, default=0.30)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def normalize_label(value: Any) -> str:
    return str(value).strip().lower().replace("_", " ")


def matches_target(label: Any, target: str) -> bool:
    normalized = normalize_label(label)
    aliases = ALIASES.get(target.lower(), {target.lower()})
    return normalized in aliases


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = []
    for views_path in args.views:
        frame = pd.DataFrame(read_jsonl(Path(views_path)))
        row_ids = list(dict.fromkeys(frame.row_id.tolist()))[: args.num_rows]
        frame = frame[
            frame.row_id.isin(row_ids)
            & frame.view_type.isin(["observed", "target_erased"])
        ]
        frame["views_source"] = str(views_path)
        selected.extend(frame.to_dict(orient="records"))

    output_path = out_dir / "detector_audit.jsonl"
    existing = read_jsonl(output_path) if output_path.exists() else []
    completed = {
        (row["views_source"], row["row_id"], row["view_type"])
        for row in existing
    }
    detector = pipeline(
        Tasks.image_object_detection,
        model=args.detector_model,
        trust_remote_code=True,
    )
    records = list(existing)
    image_cache: dict[str, dict[str, Any]] = {}
    for view in tqdm(selected, desc="independent-detector"):
        key = (view["views_source"], view["row_id"], view["view_type"])
        if key in completed:
            continue
        if view["path"] not in image_cache:
            image_cache[view["path"]] = detector(view["path"])
        result = image_cache[view["path"]]
        labels = list(result.get(OutputKeys.LABELS, []))
        scores = [float(value) for value in result.get(OutputKeys.SCORES, [])]
        target_scores = [
            score
            for label, score in zip(labels, scores)
            if matches_target(label, view["target_category"])
        ]
        record = {
            "views_source": view["views_source"],
            "row_id": view["row_id"],
            "image_id": view["image_id"],
            "target_category": view["target_category"],
            "view_type": view["view_type"],
            "erasure": view["erasure"],
            "path": view["path"],
            "detector_model": args.detector_model,
            "threshold": args.threshold,
            "target_max_score": max(target_scores, default=0.0),
            "target_detected": max(target_scores, default=0.0) >= args.threshold,
            "all_labels": [normalize_label(label) for label in labels],
            "all_scores": scores,
        }
        records.append(record)
        with output_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    data = pd.DataFrame(records).drop_duplicates(
        ["views_source", "row_id", "view_type"], keep="last"
    )
    wide = data.pivot_table(
        index=["views_source", "erasure", "row_id", "target_category"],
        columns="view_type",
        values=["target_detected", "target_max_score"],
        aggfunc="first",
    )
    wide.columns = [f"{metric}_{view}" for metric, view in wide.columns]
    wide = wide.reset_index()
    wide["detector_grounded"] = wide.target_detected_observed.astype(bool)
    wide["erased_leakage"] = wide.target_detected_target_erased.astype(bool)
    wide["score_drop"] = (
        wide.target_max_score_observed - wide.target_max_score_target_erased
    )
    wide.to_csv(out_dir / "detector_audit_pairs.csv", index=False)
    summaries = []
    for (source, erasure), group in wide.groupby(["views_source", "erasure"]):
        grounded = group[group.detector_grounded]
        summaries.append(
            {
                "views_source": source,
                "erasure": erasure,
                "rows": len(group),
                "observed_detector_recall": float(group.detector_grounded.mean()),
                "erased_detection_rate_all": float(group.erased_leakage.mean()),
                "erased_detection_rate_detector_grounded": float(grounded.erased_leakage.mean())
                if len(grounded)
                else None,
                "mean_detector_score_drop": float(group.score_drop.mean()),
                "median_detector_score_drop": float(group.score_drop.median()),
            }
        )
    pd.DataFrame(summaries).to_csv(out_dir / "detector_audit_summary.csv", index=False)
    manifest = {
        "detector_model": args.detector_model,
        "threshold": args.threshold,
        "rows_per_erasure_requested": args.num_rows,
        "independent_of_mllm": True,
        "observed_grounding_filter": True,
        "records": len(data),
    }
    (out_dir / "detector_audit_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
