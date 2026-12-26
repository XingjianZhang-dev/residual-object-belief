#!/usr/bin/env python
"""Measures of edit quality for removal and control views: edited area, boundary gradient, change outside the mask.

Usage:
  python scripts/measure_edit_quality.py --run-dir $WORK/attribution/qwen25vl7b_bbox
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from residual_belief.io import append_jsonl, done_keys, read_jsonl  # noqa: E402
from residual_belief.quality import GpuQuality  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--base-view", default="target_erased")
    parser.add_argument("--dino-id", default="facebook/dinov2-base")
    parser.add_argument("--dino-revision", default=None)
    args = parser.parse_args(argv)
    run = Path(args.run_dir)
    views = {(v["row_id"], v["view_id"]): v["path"] for v in read_jsonl(run / "views.jsonl")}
    quality_rows = read_jsonl(run / "quality.jsonl")
    out_path = run / "quality_gpu.jsonl"
    done = done_keys(out_path, ["row_id", "view_id"])
    gpu = GpuQuality(dino_id=args.dino_id, dino_revision=args.dino_revision)
    cache: dict[str, np.ndarray] = {}

    def load(path: str) -> np.ndarray:
        if path not in cache:
            if len(cache) > 64:
                cache.clear()
            cache[path] = np.asarray(Image.open(path).convert("RGB"))
        return cache[path]

    buffer = []
    for record in quality_rows:
        key = (str(record["row_id"]), str(record["view_id"]))
        if key in done or not record.get("edit_area"):
            continue
        base = load(views[(record["row_id"], args.base_view)])
        edited = load(views[(record["row_id"], record["view_id"])])
        buffer.append({
            "row_id": record["row_id"],
            "view_id": record["view_id"],
            "ring_lpips": gpu.ring_lpips(base, edited, record["edit_bbox"], int(record["ring_width"])),
            "feature_drift": gpu.feature_drift(base, edited),
            "dino_id": args.dino_id,
        })
        if len(buffer) >= 64:
            append_jsonl(out_path, buffer)
            buffer = []
    append_jsonl(out_path, buffer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
